"""wiz modules of the adapt steps (srme/wizmod.py): each equals run_step called
directly with the same parameters in seconds."""

import csv
import dataclasses
import logging

import numpy as np
import pytest

wiz = pytest.importorskip("wiz")

import wiz.modules  # noqa: E402,F401  (registers the built-in modules: in, sort, ...)
from wiz.cli import main as wiz_main  # noqa: E402
from wiz.job import build_flow, parse_job  # noqa: E402
from wiz.runtime import Flow, Gather, Module, StreamInfo, get_module  # noqa: E402
from wiz.runtime import plugins  # noqa: E402

from srme import wizmod  # noqa: E402
from srme.adapt import steps  # noqa: E402
from srme.adapt.steps import Ctx, Wrappers, build_params, run_step  # noqa: E402
from test_adapt_bitwise import OFF, gather  # noqa: E402

DT_MS = 4.0
NSHOT = 4
# per step: wiz parameters (ms) and the same in seconds for build_params
FAST = {"l2_global": ({"filter_len": 40}, {"filter_len": 0.04}),
        "l2_local": ({"filter_len": 40, "win_t": 400, "win_x": 16},
                     {"filter_len": 0.04, "win_t": 0.4, "win_x": 16}),
        "l1_match": ({"filter_len": 40}, {"filter_len": 0.04}),
        "wavelet_unary_wiener": ({"max_lag": 8}, {"max_lag": 0.008}),
        "curvelet_match": ({}, {}),
        "curvelet_separation": ({"lambda1": 2.0}, {"lambda1": 2.0})}


def _shots(n=NSHOT):
    """n shots of the bitwise-test gather, each scaled and shifted a little."""
    D, M, ctx = gather()
    ord2 = ctx.aux["predict@ord2"]
    out = []
    for i in range(n):
        k = 1.0 + 0.1 * i
        out.append({"TRACE": (k * np.roll(D, i, axis=1)).astype(np.float32),
                    "MODEL": (k * np.roll(M, i, axis=1)).astype(np.float32),
                    "ORD2": (k * np.roll(ord2, i, axis=1)).astype(np.float32)})
    return out


def _headers(i, ntr=len(OFF)):
    return {"fldr": np.full(ntr, i + 1, np.int32),
            "offset": (-OFF).astype(np.float32),          # signed: the module takes |offset|
            "sx": np.full(ntr, 1000.0 + 50 * i), "gx": 1000.0 + 50 * i - OFF,
            "wb_twt": (620.0 + 0.1 * OFF + 5 * i).astype(np.float32)}


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    path = tmp_path_factory.mktemp("wiz") / "shots.wiz"
    with wiz.DatasetWriter(path, nt=400, dt=DT_MS, t0=0.0, sorted_by=["fldr"]) as w:
        for v in ("TRACE", "MODEL", "ORD2"):
            w.define_vector(v)
        w.define("offset", "f32", units="m")
        w.define("sx", "f64", units="m")
        w.define("gx", "f64", units="m")
        w.define("wb_twt", "f32", units="ms")
        for i, vecs in enumerate(_shots()):
            w.append(vecs, _headers(i))
    return path


class Capture(Module):
    name = "capture"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.gathers = []

    def process(self, g):
        self.gathers.append(g)
        yield g


def run(dataset, module: str, **values) -> list:
    cap = Capture()
    Flow([get_module("in")(file=str(dataset)), get_module(module)(**values), cap]) \
        .run(progress_interval=1e9)
    return cap.gathers


def direct(g, step, p, wrap=None, aux=None):
    ctx = Ctx(DT_MS / 1000, 0.0, np.abs(g.headers["offset"].astype(np.float64)),
              g.headers["sx"].astype(np.float64), g.headers["gx"].astype(np.float64),
              key=g.key, aux=aux or {})
    return run_step(step, g.vectors["TRACE"], g.vectors["MODEL"], ctx, p, wrap)


def same(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=0)
    assert np.array_equal(a, b)                  # ms -> s conversion is exact here


# ------------------------------------------------------------------ steps
@pytest.mark.parametrize("step", sorted(FAST))
def test_module_equals_run_step(dataset, step):
    ms, sec = FAST[step]
    gs = run(dataset, wizmod.module_name(step), out="MATCHED", primaries="PEST", **ms)
    assert [g.key for g in gs] == [(i + 1,) for i in range(NSHOT)]
    p = build_params(step, sec)
    for g in gs:
        matched, p_est, _ = direct(g, step, p)
        same(g.vectors["MATCHED"], matched)
        same(g.vectors["PEST"], p_est)
        assert set(g.vectors) == {"TRACE", "MODEL", "ORD2", "MATCHED", "PEST"}


def test_every_step_has_a_module():
    assert set(FAST) == set(steps.REGISTRY) - {"scale_test"}
    assert {wizmod.module_name(s) for s in FAST} == {
        "adapt_l2_global", "adapt_l2_local", "adapt_l1", "adapt_wavelet",
        "adapt_curvelet_match", "adapt_curvelet_sep"}
    for s in FAST:
        assert get_module(wizmod.module_name(s)).adapt_step == s


def test_future_step_gets_a_generic_name():
    @dataclasses.dataclass
    class P:
        lag: float = 0.012                       # s
        factor: float = 1.0
    steps.register("future_thing", P)(lambda D, M, ctx, p: (M, {}))
    try:
        cls = wizmod.make_module("future_thing")
        assert cls.name == "adapt_future_thing"
        assert next(p for p in cls.params if p.name == "lag").default == 0.012
    finally:
        steps.REGISTRY.pop("future_thing")


def test_seconds_are_given_in_ms():
    cls = get_module("adapt_l2_local")
    prm = {p.name: p for p in cls.params}
    assert prm["filter_len"].default == 60.0 and prm["win_t"].default == 500.0
    assert prm["filter_len"].help.startswith("ms")
    assert prm["zone_tmin"].help.startswith("ms") and prm["zone_taper_t"].default == 100.0
    assert prm["protect_taper"].default == 80.0
    assert prm["win_x"].help.startswith("traces") and prm["band_fmin"].help.startswith("Hz")
    assert prm["zone_hmin"].help.startswith("m") and prm["zone_taper_h"].default == 200.0
    m = cls(out="X", filter_len=40, win_t=250)
    p = m._params()
    assert (p.filter_len, p.win_t) == (0.04, 0.25)
    assert p == build_params("l2_local", {"filter_len": 0.04, "win_t": 0.25})
    w = get_module("adapt_wavelet")(out="X", max_lag=12, fmin=4)
    assert (w._params().max_lag, w._params().fmin) == (0.012, 4.0)        # Hz unchanged
    assert get_module("adapt_wavelet")(out="X")._params() == build_params("wavelet_unary_wiener", {})
    z = get_module("adapt_l2_global")(out="X", zone_tmin=400, zone_hmax=900, zone_taper_t=50)
    assert z._wrappers().zone == {"tmin": 0.4, "tmax": None, "hmin": None, "hmax": 900.0,
                                  "taper_t": 0.05, "taper_h": 200.0, "outside": "model"}


def test_regressors_second_vector_and_hilbert(dataset):
    gs = run(dataset, "adapt_l2_local", out="MATCHED", filter_len=40, win_t=400, win_x=16,
             regressors="MODEL,MODEL:hilbert,ORD2")
    p = build_params("l2_local", {"filter_len": 0.04, "win_t": 0.4, "win_x": 16,
                                  "regressors": ["model", "model:hilbert", "ORD2"]})
    for g in gs:
        same(g.vectors["MATCHED"], direct(g, "l2_local", p, aux={"ORD2": g.vectors["ORD2"]})[0])
    # the model vector is whatever model= names
    gs2 = run(dataset, "adapt_l2_global", model="ORD2", out="M2", filter_len=40,
              regressors="ORD2,MODEL:hilbert")
    m = get_module("adapt_l2_global")(model="ORD2", out="M2", regressors="ORD2,MODEL:hilbert")
    assert m._regressors() == ["model", "MODEL:hilbert"] and m._aux_vectors() == ["MODEL"]
    g = gs2[0]
    ctx = Ctx(0.004, 0.0, np.abs(g.headers["offset"].astype(np.float64)), g.headers["sx"],
              g.headers["gx"], aux={"MODEL": g.vectors["MODEL"]})
    ref = run_step("l2_global", g.vectors["TRACE"], g.vectors["ORD2"], ctx,
                   build_params("l2_global", {"filter_len": 0.04,
                                              "regressors": ["model", "MODEL:hilbert"]}))[0]
    same(g.vectors["M2"], ref)


def test_protect_from_expression_and_wrappers(dataset):
    gs = run(dataset, "adapt_l2_global", out="MATCHED", filter_len=40, protect="wb_twt-50",
             protect_taper=60, band_fmin=8, band_fmax=45, band_taper=3,
             zone_tmax=1400, zone_hmax=900, zone_outside="zero")
    p = build_params("l2_global", {"filter_len": 0.04})
    for g in gs:
        times = (g.headers["wb_twt"].astype(np.float64) - 50) / 1000
        wrap = Wrappers(band={"fmin": 8.0, "fmax": 45.0, "taper": 3.0},
                        zone={"tmin": None, "tmax": 1.4, "hmin": None, "hmax": 900.0,
                              "taper_t": 0.1, "taper_h": 200.0, "outside": "zero"},
                        protect={"times": times, "taper": 0.06})
        out = g.vectors["MATCHED"]
        same(out, direct(g, "l2_global", p, wrap)[0])
        t = 0.004 * np.arange(400)
        assert all(np.all(out[i, t <= times[i]] == 0) for i in range(g.ntr))
        assert np.any(out != 0)


def test_workers_equal_serial(dataset, tmp_path):
    many = tmp_path / "many.wiz"
    shots = _shots(1)[0]
    with wiz.DatasetWriter(many, nt=400, dt=DT_MS, t0=0.0, sorted_by=["fldr"]) as w:
        for i in range(11):                      # more gathers than the 4 x 2 lookahead
            w.append({k: np.roll(v, 3 * i, axis=1) for k, v in shots.items()}, _headers(i))
    kw = dict(out="MATCHED", primaries="PEST", filter_len=40, regressors="MODEL,ORD2")
    one = run(many, "adapt_l2_global", **kw)
    two = run(many, "adapt_l2_global", workers=2, **kw)
    assert [g.key for g in two] == [g.key for g in one] == [(i + 1,) for i in range(11)]
    for a, b in zip(one, two):
        assert np.array_equal(a.vectors["MATCHED"], b.vectors["MATCHED"])
        assert np.array_equal(a.vectors["PEST"], b.vectors["PEST"])


def test_diagnostics(dataset, tmp_path, capsys):
    csv_path, npz_path = tmp_path / "d.csv", tmp_path / "d.npz"
    # per-gather lines are at debug level: wiz runs flows at INFO, so enable the module
    # (the flow logs to stderr and does not propagate, hence capsys)
    logger = logging.getLogger("wiz.flow.adapt_l2_local")
    logger.setLevel(logging.DEBUG)
    try:
        gs = run(dataset, "adapt_l2_local", out="MATCHED", filter_len=40, win_t=400,
                 win_x=16, diag=str(csv_path), diag_npz=str(npz_path))
    finally:
        logger.setLevel(logging.NOTSET)
    p = build_params("l2_local", {"filter_len": 0.04, "win_t": 0.4, "win_x": 16})
    diags = [direct(g, "l2_local", p)[2] for g in gs]
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == NSHOT and rows[0]["fldr"] == "1" and rows[0]["ntr"] == str(len(OFF))
    for row, d in zip(rows, diags):
        for k in ("rms_model", "rms_matched", "rms_change", "dof_ratio", "win_t_s"):
            assert float(row[k]) == pytest.approx(d[k], rel=1e-12)
        assert int(row["windows"]) == d["windows"]
        assert "filters" not in row                      # arrays go to the npz
    z = np.load(npz_path)
    assert set(z.files) == {f"{i + 1}/{k}" for i in range(NSHOT) for k in ("filters", "lags")}
    assert np.array_equal(z["3/filters"], diags[2]["filters"])
    msgs = capsys.readouterr().err.splitlines()
    assert sum("adapt_l2_local: gather (" in m and "rms_change=" in m for m in msgs) == NSHOT
    med = float(np.median([d["rms_matched"] for d in diags]))
    assert any("median" in m and f"rms_matched={med:.6g}" in m for m in msgs)


# ------------------------------------------------------------------ validation
class Src(Module):
    """A source that fails the test if any data is read."""
    name = "src"
    is_source = True
    trace_behavior = "generating"
    t0 = 0.0
    gathers: list = []

    def validate(self, info):
        return StreamInfo(nt=400, dt=DT_MS, t0=self.t0, sort_keys=["fldr"], grouped=True,
                          attributes={k: {"type": "f64"} for k in
                                      ("fldr", "offset", "sx", "gx", "wb_twt", "delrt")},
                          vectors={"TRACE": {"type": "f32"}, "MODEL": {"type": "f32"}})

    def generate(self):
        if not self.gathers:
            raise AssertionError("data was read")
        yield from self.gathers


@pytest.mark.parametrize("values,match", [
    ({"model": "NOPE"}, "parameter 'model': no vector NOPE in the stream"),
    ({"regressors": "MODEL,NOPE:hilbert"}, "parameter 'regressors': no vector NOPE"),
    ({"regressors": "MODEL:sqrt"}, "parameter 'regressors': 'MODEL:sqrt': the only suffix"),
    ({"filter_len": 0}, "parameter 'filter_len': filter_len must be > 0"),
    ({"win_t": -10}, "parameter 'win_t': win_t > 0"),
    ({"method": "l3"}, "parameter 'method': method must be l2|l1"),
    ({"out": "MODEL"}, "parameter 'out': vector MODEL already exists"),
    ({"out": "matched"}, "parameter 'out': 'matched' is not a vector name"),
    ({"band_fmin": 30, "band_fmax": 10}, "band_fmax must exceed band_fmin"),
    ({"protect": "wb_twt - nope"}, "parameter 'protect': unknown attribute"),
    ({"protect": "TRACE"}, "cannot use vectors"),
    ({"diag": "/no/such/dir/d.csv"}, "parameter 'diag': directory /no/such/dir"),
])
def test_bad_parameters_fail_at_validation(values, match):
    kw = {"out": "MATCHED", **values}
    flow = Flow([Src(), get_module("adapt_l2_local")(**kw), Capture()])
    with pytest.raises(wiz.WizError, match=match.replace("(", r"\(")):
        flow.run(progress_interval=1e9)          # Src.generate would raise AssertionError


def test_job_file_errors_point_at_the_parameter():
    line = "adapt_l2_local out=MATCHED filter_len=0"
    text = f"src\n{line}\n"
    flow = build_flow(parse_job(text, "a.job"), "a.job",
                      {"src": Src, "adapt_l2_local": get_module("adapt_l2_local"),
                       "capture": Capture})
    col = line.index("=0") + 2                     # the value at fault, 1-based
    with pytest.raises(wiz.WizError, match=rf"^a\.job:2:{col}: adapt_l2_local: parameter "
                                           r"'filter_len': filter_len must be > 0"):
        flow.validate()


def test_t0_from_delrt(dataset):
    vecs = _shots(1)[0]
    hdr = {k: np.asarray(v, np.float64) for k, v in _headers(0).items()}

    class NoT0(Src):
        t0 = None
    NoT0.gathers = [Gather((1,), dict(hdr, delrt=np.full(len(OFF), 200.0)),
                           {k: vecs[k] for k in ("TRACE", "MODEL")})]
    cap = Capture()
    Flow([NoT0(), get_module("adapt_l2_global")(out="X", filter_len=40, zone_tmin=600), cap]) \
        .run(progress_interval=1e9)
    g = cap.gathers[0]
    ctx = Ctx(0.004, 0.2, np.abs(hdr["offset"]), hdr["sx"], hdr["gx"])
    wrap = Wrappers(zone={"tmin": 0.6, "tmax": None, "hmin": None, "hmax": None,
                          "taper_t": 0.1, "taper_h": 200.0, "outside": "model"})
    same(g.vectors["X"], run_step("l2_global", vecs["TRACE"], vecs["MODEL"], ctx,
                                  build_params("l2_global", {"filter_len": 0.04}), wrap)[0])
    delrt = np.full(len(OFF), 200.0)
    delrt[3] = 204.0
    NoT0.gathers = [Gather((1,), dict(hdr, delrt=delrt), {k: vecs[k] for k in ("TRACE", "MODEL")})]
    with pytest.raises(wiz.WizError, match=r"delrt varies within gather \(1,\)"):
        Flow([NoT0(), get_module("adapt_l2_global")(out="X"), Capture()]).run(progress_interval=1e9)


# ------------------------------------------------------------------ plugin
def test_wiz_modules_lists_the_six_from_srme(monkeypatch, capsys):
    monkeypatch.setattr(plugins, "_loaded", False)      # load the installed entry points
    assert wiz_main(["modules"]) == 0
    out, err = capsys.readouterr()
    rows = {line.split()[0]: line.split()[1] for line in out.splitlines()}
    for name in ("adapt_l2_global", "adapt_l2_local", "adapt_l1", "adapt_wavelet",
                 "adapt_curvelet_match", "adapt_curvelet_sep"):
        assert rows[name] == "srme", (name, rows.get(name))
    assert "srme" not in err                            # the plugin loaded without warnings
