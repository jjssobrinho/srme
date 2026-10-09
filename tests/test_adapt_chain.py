"""Adapt chain: shared utilities, the step contract, each step, the runner
(order, intermediates, restart, init, domains) and the regression against the
former pass engine (tests/_legacy_adapt.py, frozen at 42dc6a6)."""

from dataclasses import dataclass

import numpy as np
import pytest

from _legacy_adapt import legacy_matched
from conftest import LAYER, PREDICT, layer_cfg, run_steps
from srme import config as cfgmod
from srme.adapt import band, matching, patches, safeguards, sorting, steps, transforms
from srme.adapt.steps import Ctx, build_params, run_step
from srme.adapt.steps import l2 as l2step
from srme.geometry import Geometry
from srme.stages import adapt
from srme.stages.adapt import _save_diagnostics
from srme.store import StageReader
from srme.wavelet import ricker

DT = 0.004


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a, float) - b) / np.linalg.norm(b))


def events(offsets, nt, evs, f0=20.0):
    """Hyperbolic events (t0, v, amplitude); v None = flat."""
    t = DT * np.arange(nt)
    out = np.zeros((len(offsets), nt))
    for t0, v, a in evs:
        tx = np.sqrt(t0 ** 2 + (offsets / v) ** 2) if v else t0 + 0 * offsets
        for i, ti in enumerate(tx):
            out[i] += a * ricker(t - ti, f0)
    return out


OFF = 25.0 * np.arange(48)
NT = 400
CTX = Ctx(DT, 0.0, OFF, -OFF, 0 * OFF)
PRIM = events(OFF, NT, [(0.5, 1800, 1.0), (0.9, 2400, 0.8)])
MULT = events(OFF, NT, [(0.7, 1500, 1.0), (1.1, 1500, -0.7)])


# ================================================================ utilities
@pytest.mark.parametrize("shape,wx,wt,ov", [((37, 300), 8, 64, 0.5), ((5, 129), 16, 40, 0.75),
                                            ((20, 50), 7, 50, 0.0)])
def test_overlap_add_is_exact_for_identity(rng, shape, wx, wt, ov):
    x = rng.standard_normal(shape)
    WX, WT = patches.make_2d(shape, wx, wt, ov, ov)
    pieces = [[patches.extract(x, WX, WT, i, j) for j in range(len(WT))] for i in range(len(WX))]
    assert np.abs(patches.overlap_add(pieces, WX, WT, shape) - x).max() < 1e-12
    # 2D tapers are a partition of unity, and a constant per-patch value a constant field
    assert np.allclose(patches.field(np.ones((len(WX), len(WT))), WX, WT), 1.0, atol=1e-12)
    vals = np.full((3, len(WX), len(WT)), 2.5 - 1j)
    assert np.allclose(patches.field(vals, WX, WT), 2.5 - 1j, atol=1e-12)


def test_patch_halo_has_true_neighbours(rng):
    x = rng.standard_normal((6, 100))
    WX, WT = patches.make_2d(x.shape, 6, 40)
    p = patches.extract(x, WX, WT, 0, 1, halo_t=5)
    a = WT.starts[1]
    assert p.shape == (6, 40 + 10)
    assert np.array_equal(p[:, 5:-5], x[:, a:a + 40])
    assert np.array_equal(p[:, :5], x[:, a - 5:a])
    q = patches.extract(x, WX, WT, 0, 0, halo_t=5)             # record start: zeros
    assert np.all(q[:, :5] == 0)


def test_band_split_sums_exactly_and_passes_out_of_band(rng):
    x = rng.standard_normal((4, 256))
    xin, xout = band.split(x, DT, 10.0, 40.0, taper=3.0)
    assert np.abs(xin + xout - x).max() < 1e-12
    t = DT * np.arange(500)
    env = np.exp(-((t - 1.0) / 0.25) ** 2)                   # well inside the record

    def tones(*fs):
        return env * sum(np.cos(2 * np.pi * f * t) for f in fs)
    inside, outside = tones(18.0, 25.0, 32.0), tones(3.0, 52.0)
    assert rel(band.bandpass(inside, DT, 10.0, 40.0, 3.0), inside) < 0.02
    assert np.linalg.norm(band.bandpass(outside, DT, 10.0, 40.0, 3.0)) < 0.02 * np.linalg.norm(outside)


@dataclass
class ScaleParams:
    factor: float = 1.0


def _scale(D, M, ctx, p):
    return (p.factor * np.asarray(M, np.float64)).astype(np.float32), \
        {"factor": p.factor, "domain": sorting.DOMAINS.index(ctx.domain), "ntr": D.shape[0]}


@pytest.fixture(scope="module")
def scale_step():
    """A trivial registered step (matched = factor * M) to test the runner."""
    steps.register("scale_test", ScaleParams)(_scale)
    yield "scale_test"
    steps.REGISTRY.pop("scale_test", None)


def test_band_wrapper_only_changes_the_band(scale_step):
    D = (PRIM + MULT).astype(np.float32)
    M = MULT.astype(np.float32)
    wrap = steps.Wrappers(band={"fmin": 15.0, "fmax": 30.0, "taper": 3.0})
    m, pe, _ = run_step(scale_step, D, M, CTX, ScaleParams(2.0), wrap)
    # matched = 2 B M + (M - B M) = M + B M  ->  the change is exactly the in-band model
    Mb = band.bandpass(M, DT, 15.0, 30.0, 3.0)
    assert np.abs((m - M) - Mb).max() < 1e-5 * np.abs(M).max()
    # identity step: model passes through unchanged (to float32 rounding)
    m1, _, _ = run_step(scale_step, D, M, CTX, ScaleParams(1.0), wrap)
    assert np.abs(m1 - M).max() < 1e-6 * np.abs(M).max()


def test_clip_gain_and_smooth_params():
    g = np.array([0.0, 0.2, 1.0, 5.0])
    s = safeguards.clip_gain(g, 0.5, 2.0)
    assert np.allclose(s * g, [0.0, 0.5, 1.0, 2.0]) and s[0] == 1.0
    # constant parameters stay constant; dead windows stay dead and do not pull
    v = np.ones((5, 6, 3)) * np.array([1.0, 2.0, 3.0])
    v[2, 3] = 0.0
    sm = safeguards.smooth_params(v, (3, 3), axes=(0, 1))
    assert np.all(sm[2, 3] == 0)
    live = np.ones((5, 6), bool)
    live[2, 3] = False
    assert np.allclose(sm[live], v[live])
    # an outlier window is spread over its neighbours (complex too)
    c = np.ones((7, 7), complex)
    c[3, 3] = 10 + 10j
    sc = safeguards.smooth_params(c, (3, 3), axes=(0, 1))
    assert np.isclose(sc[3, 3], (8 + c[3, 3]) / 9)            # 3 x 3 average
    assert np.allclose(sc[0, 0], 1.0)


def test_zone_and_protect_wrappers(scale_step):
    D = (PRIM + MULT).astype(np.float32)
    M = MULT.astype(np.float32)
    t = DT * np.arange(NT)
    zw = steps.Wrappers(zone={"tmin": 0.6, "tmax": 1.0, "hmin": None, "hmax": None,
                              "taper_t": 0.1, "taper_h": 200.0, "outside": "model"})
    m, _, _ = run_step(scale_step, D, M, CTX, ScaleParams(2.0), zw)
    assert np.array_equal(m[:, t <= 0.6], M[:, t <= 0.6])
    assert np.allclose(m[:, (t >= 0.7) & (t <= 0.9)], 2 * M[:, (t >= 0.7) & (t <= 0.9)])
    zw.zone["outside"] = "zero"
    m, _, _ = run_step(scale_step, D, M, CTX, ScaleParams(2.0), zw)
    assert np.all(m[:, t >= 1.0] == 0)
    curve = [[0.0, 0.8], [1200.0, 1.0]]
    pw = steps.Wrappers(protect={"curve": curve, "taper": 0.05})
    m, pe, _ = run_step(scale_step, D, M, CTX, ScaleParams(1.0), pw)
    tc = np.interp(OFF, [0, 1200], [0.8, 1.0])
    above = t[None, :] <= tc[:, None]
    assert np.all(m[above] == 0) and np.array_equal(pe[above], D[above])
    below = t[None, :] >= tc[:, None] + 0.05
    assert np.array_equal(m[below], M[below])


# ================================================================ sorting
def _geom(nshot=9, nchan=6, dx=12.5, shot_step=25.0, side=-1):
    return Geometry(dt=DT, ns=10, t0=0.0, dx=dx, grid_origin=0.0, ngrid=100,
                    shot_x=1000.0 + shot_step * np.arange(nshot),
                    shot_fldr=np.arange(1, nshot + 1), offsets=100.0 + dx * np.arange(nchan),
                    cable_side=side, src_depth=7.5, rec_depth=7.5)


@pytest.mark.parametrize("domain", ["shot", "common_offset", "offset", "common_receiver"])
def test_sort_unsort_round_trip(rng, domain):
    g = _geom()
    cube = rng.standard_normal((g.nshot, g.nchan, g.ns)).astype(np.float32)
    gs = sorting.gathers(g, domain)
    seen = np.zeros((g.nshot, g.nchan), int)
    out = np.zeros_like(cube)
    for ga in gs:
        seen[ga.ishot, ga.ichan] += 1
        ga.put(out, ga.take(cube))
    assert np.all(seen == 1)
    assert np.array_equal(out, cube)


def test_common_receiver_gathers():
    g = _geom()
    gs = sorting.gathers(g, "common_receiver")
    gx = sorting.receiver_x(g)
    assert len(gs) == len(np.unique(gx))
    for ga in gs:
        x = gx[ga.ishot, ga.ichan]
        assert np.allclose(x, x[0]) and ga.key == ("gx", x[0])
        assert np.all(np.diff(g.shot_x[ga.ishot]) > 0)          # ordered by shot x
    # receiver every 12.5 m, shots every 25 m: interior fold = nchan / 2
    assert max(len(ga.ishot) for ga in gs) == g.nchan // 2
    tm = sorting.trace_meta(g, gs[3])
    assert np.allclose(tm["rec_x"], tm["src_x"] - tm["offsets"])


# ================================================================ transforms
@pytest.mark.parametrize("shape", [(37, 300), (64, 256), (20, 51), (120, 876)])
def test_wedge_frame_is_tight_and_real(rng, shape):
    """Odd and even padded time lengths (120 x 876 pads to 150 x 1100, the real-data
    size): with an even length the time-Nyquist column must be symmetric in kx."""
    x = rng.standard_normal(shape)
    fr = transforms.WedgeFrame(x.shape, 4, 8)
    assert np.allclose((fr.windows ** 2).sum(0), 1.0)
    c = fr.analysis(x)
    assert c.dtype == np.float64 and c.shape[0] == fr.nwedges == 1 + 8 + 8 + 16
    assert np.abs(fr.synthesis(c) - x).max() < 1e-12
    assert np.sum(c ** 2) == pytest.approx(np.sum(x ** 2), rel=1e-10)   # Parseval
    # adjoint on the padded plane: <A c, y> = <c, A^T y>
    y = rng.standard_normal((fr.nx, fr.nt2))
    lhs = np.sum(fr.synthesis(c, crop=False) * y)
    assert lhs == pytest.approx(np.sum(c * fr.analysis_padded(y)), rel=1e-10)


def test_wedge_frame_separates_dips():
    """A flat event and a steep event land in different orientation wedges."""
    off = 25.0 * np.arange(64)
    flat = events(off, 256, [(0.5, None, 1.0)])
    steep = np.stack([np.roll(flat[0], 2 * i) for i in range(64)])
    fr = transforms.WedgeFrame(flat.shape, 4, 8)
    ef = np.sum(fr.analysis(flat) ** 2, axis=(1, 2))
    es = np.sum(fr.analysis(steep) ** 2, axis=(1, 2))
    assert np.argmax(ef) != np.argmax(es)
    overlap = np.sum(np.sqrt(ef * es)) / np.sqrt(ef.sum() * es.sum())
    assert overlap < 0.3, overlap


# ================================================================ step contract
FAST = {"l2_global": {"filter_len": 0.04},
        "l2_local": {"filter_len": 0.04, "win_t": 0.4, "win_x": 16},
        "wavelet_unary_wiener": {},
        "curvelet_separation": {},
        "curvelet_match": {},
        "l1_match": {"filter_len": 0.04}}


def test_every_registered_step_is_covered():
    assert set(FAST) == set(steps.REGISTRY) - {"scale_test"}


@pytest.mark.parametrize("name", sorted(FAST))
def test_step_contract(name, tmp_path):
    D = (PRIM + MULT).astype(np.float32)
    M = (1.1 * MULT).astype(np.float32)
    D0, M0 = D.copy(), M.copy()
    p = build_params(name, FAST[name])
    ctx = Ctx(DT, 0.0, OFF, -OFF, 0 * OFF, aux={"pred": M})
    m1, pe1, d1 = run_step(name, D, M, ctx, p)
    m2, pe2, d2 = run_step(name, D, M, ctx, p)
    assert np.array_equal(D, D0) and np.array_equal(M, M0)            # inputs untouched
    assert m1.dtype == np.float32 and m1.shape == D.shape
    assert np.array_equal(m1, m2) and np.array_equal(pe1, pe2)         # deterministic
    assert np.array_equal(pe1, D - m1)                                 # P_est = D - matched
    assert rel(pe1, PRIM) < 0.3                                        # it does subtract
    _save_diagnostics(tmp_path / "d.npz", [d1, d2])                    # serialisable
    z = np.load(tmp_path / "d.npz")
    assert "rms_change" in z and z["rms_change"].shape == (2,)
    # no model, nothing to subtract
    mz, pz, _ = run_step(name, D, np.zeros_like(M), Ctx(DT, 0.0, OFF, -OFF, 0 * OFF,
                                                         aux={"pred": 0 * M}), p)
    assert np.abs(mz).max() <= 1e-4 * np.abs(D).max()


def test_steps_cannot_write_their_inputs():
    @dataclass
    class P:
        pass

    def bad(D, M, ctx, p):
        M[0, 0] = 1.0
        return M, {}
    steps.register("bad_test", P)(bad)
    try:
        with pytest.raises(ValueError, match="read-only"):
            run_step("bad_test", np.zeros((2, 4), np.float32), np.zeros((2, 4), np.float32),
                     Ctx(DT, 0.0, np.zeros(2), np.zeros(2), np.zeros(2)), P())
    finally:
        steps.REGISTRY.pop("bad_test")


# ================================================================ individual steps
def test_l2_local_is_the_former_matching(rng):
    D = (PRIM + MULT).astype(np.float32)
    M = (0.8 * MULT).astype(np.float32)
    p = build_params("l2_local", {"filter_len": 0.04, "win_t": 0.4, "win_x": 16, "max_gain": 1.5})
    m, _, d = run_step("l2_local", D, M, CTX, p)
    mp = l2step.matching_params(p, DT)
    ref, filt = matching.match_gather(D, [M], mp)
    assert np.array_equal(m, ref.astype(np.float32))
    assert np.array_equal(d["filters"], filt.astype(np.float32))


def test_l2_global_is_one_least_squares_filter():
    D = (PRIM + MULT).astype(np.float32)
    M = np.roll(0.7 * MULT, 2, axis=1).astype(np.float32)
    m, _, d = run_step("l2_global", D, M, CTX, build_params("l2_global", {"filter_len": 0.04}))
    f = matching.estimate(D, M, 5, damping=1e-3)
    assert np.allclose(m, matching.apply(M, f), atol=1e-5 * np.abs(m).max())
    assert np.allclose(d["filters"][0], f, atol=1e-5)
    assert rel(D - m, PRIM) < 0.1


def test_l2_local_gain_clip_and_smoothing(rng):
    D = (PRIM + MULT).astype(np.float32)
    weak = (0.01 * MULT).astype(np.float32)
    free, _, _ = run_step("l2_local", D, weak, CTX, build_params("l2_local", FAST["l2_local"]))
    assert np.linalg.norm(free) > 30 * np.linalg.norm(weak)
    p = build_params("l2_local", {**FAST["l2_local"], "gain_clip": [0.5, 2.0]})
    m, _, d = run_step("l2_local", D, weak, CTX, p)
    assert np.linalg.norm(m) <= 2.0 * np.linalg.norm(weak) * 1.1
    assert d["gain_before_clip"].max() > 10
    # smoothing makes the filters vary less from window to window
    pr = build_params("l2_local", FAST["l2_local"])
    ps = build_params("l2_local", {**FAST["l2_local"], "smooth": [3, 3]})
    fr = run_step("l2_local", D, MULT.astype(np.float32), CTX, pr)[2]["filters"]
    fs = run_step("l2_local", D, MULT.astype(np.float32), CTX, ps)[2]["filters"]
    tv = lambda f: np.abs(np.diff(f, axis=1)).sum() + np.abs(np.diff(f, axis=0)).sum()
    assert tv(fs) < 0.7 * tv(fr)


# ================================================================ runner (stage)
@pytest.fixture(scope="module")
def chain_run(tmp_path_factory, layer_survey):
    root = tmp_path_factory.mktemp("chain")
    cfg = layer_cfg(root, layer_survey)
    run_steps(cfg, PREDICT)
    from srme.cli import step_module
    v = layer_cfg(root, layer_survey, operator={"angles": "vertical"},
                  predict={"operator": "operator@vert"})
    step_module("operator").run(v, variant="vert")
    step_module("predict").run(v, variant="vert")
    return root, layer_survey


def _cfg(chain_run, **adapt_section):
    root, data = chain_run
    return layer_cfg(root, data, adapt=adapt_section)


def _arr(r, name):
    return np.array(r.array(name))


def test_chain_order_domains_and_intermediates(chain_run, scale_step):
    cfg = _cfg(chain_run, chain=[
        {"step": scale_step, "params": {"factor": 2.0}},
        {"step": scale_step, "name": "half", "domain": "common_receiver", "params": {"factor": 0.5}},
        {"step": scale_step, "name": "triple", "domain": "common_offset", "params": {"factor": 3.0}}])
    adapt.run(cfg, variant="order")
    r = StageReader(cfg, "adapt@order")
    pred = _arr(StageReader(cfg, "predict"), "pred")
    target = _arr(StageReader(cfg, "direct"), "data")
    dirs = ["00_scale_test", "01_scale_test", "02_scale_test"]
    for d in dirs:
        for f in ("matched.npy", "p_est.npy", "diagnostics.npz", "gathers.json", "step.json"):
            assert (r.path / d / f).exists(), (d, f)
        assert np.array_equal(_arr(r, f"{d}/p_est"), target - _arr(r, f"{d}/matched"))
    assert np.array_equal(_arr(r, "00_scale_test/matched"), 2 * pred)
    assert np.array_equal(_arr(r, "01_scale_test/matched"), pred)   # receiver sort round trip
    assert np.array_equal(_arr(r, "02_scale_test/matched"), (3.0 * pred.astype(np.float64)).astype(np.float32))
    s = r.json("chain.json")
    assert [x["name"] for x in s] == ["scale_test", "half", "triple"]
    assert [x["domain"] for x in s] == ["shot", "common_receiver", "common_offset"]
    dg = [np.load(r.path / d / "diagnostics.npz") for d in dirs]
    assert [float(z["factor"][0]) for z in dg] == [2.0, 0.5, 3.0]
    assert len(r.json("01_scale_test/gathers.json")) > LAYER["nshot"]
    assert len(r.json("02_scale_test/gathers.json")) == LAYER["nchan"]
    assert len({x["hash"] for x in s}) == 3
    # step files are covered by the provenance hashes
    assert "01_scale_test/matched.npy" in r.provenance["outputs_sha256"]


RESTART_CHAIN = [{"step": "wavelet_unary_wiener", "params": {"n_traces": 7}},
                 {"step": "l2_global", "params": {"filter_len": 0.04}},
                 {"step": "l2_local", "params": {"filter_len": 0.04, "win_x": 16}}]


def test_restart_from_step_reproduces_full_run(chain_run, tmp_path):
    cfg = _cfg(chain_run, chain=RESTART_CHAIN)
    adapt.run(cfg, variant="rs")
    r = StageReader(cfg, "adapt@rs")
    full = {n: _arr(r, n) for n in ("matched", "demult", "data", "00_wavelet_unary_wiener/matched",
                                    "01_l2_global/matched",
                                    "02_l2_local/matched", "02_l2_local/p_est")}
    for k in (2, 1):
        adapt.run(cfg, variant="rs", from_step=k)
        r = StageReader(cfg, "adapt@rs")
        for n, a in full.items():
            assert np.array_equal(_arr(r, n), a), (k, n)
        s = r.json("chain.json")
        assert [x.get("reused", False) for x in s] == [True] * k + [False] * (3 - k)
        assert r.provenance["adapt_chain"]["reused_steps"] == k
    # a changed step 1 cannot be reused, but can be the restart point
    ch = [dict(c) for c in RESTART_CHAIN]
    ch[1] = {"step": "l2_global", "params": {"filter_len": 0.06}}
    cfg2 = _cfg(chain_run, chain=ch)
    with pytest.raises(ValueError, match="step 1 .* changed"):
        adapt.run(cfg2, variant="rs", from_step=2)
    adapt.run(cfg2, variant="rs", from_step=1)
    r = StageReader(cfg2, "adapt@rs")
    assert np.array_equal(_arr(r, "00_wavelet_unary_wiener/matched"),
                          full["00_wavelet_unary_wiener/matched"])
    assert not np.array_equal(_arr(r, "01_l2_global/matched"), full["01_l2_global/matched"])
    # the CLI flag
    from srme.cli import main
    p = tmp_path / "run.yaml"
    cfgmod.dump(cfg2, p)
    assert main(["adapt", "--config", str(p), "--variant", "rs", "--from-step", "2"]) == 0
    assert main(["adapt", "--config", str(p), "--variant", "nope", "--from-step", "1"]) == 1


def test_init_from_saved_step(chain_run):
    """A different chain started from step 1 of a saved chain = that chain's step 2."""
    full = _cfg(chain_run, chain=RESTART_CHAIN)
    adapt.run(full, variant="initsrc")
    src = StageReader(full, "adapt@initsrc")
    cfg = _cfg(chain_run, init={"stage": "adapt@initsrc", "step": 1}, chain=[RESTART_CHAIN[2]])
    adapt.run(cfg, variant="initdst")
    r = StageReader(cfg, "adapt@initdst")
    assert np.array_equal(_arr(r, "matched"), _arr(src, "02_l2_local/matched"))
    assert "adapt@initsrc" in r.provenance["upstream"]


def test_protect_above_water_bottom_multiple(chain_run):
    cfg = _cfg(chain_run, chain=[{"params": {"win_x": 16}, "protect": {"lead": 0.05, "taper": 0.05}}])
    adapt.run(cfg, variant="prot")
    m = _arr(StageReader(cfg, "adapt@prot"), "matched")
    t_wb1 = 4 * 450.0 / 1500.0 - 0.05                       # zero offset, minus lead
    assert np.all(m[:, 0, : int(t_wb1 / LAYER["dt"])] == 0)
    assert np.abs(m[:, 0, int((t_wb1 + 0.1) / LAYER["dt"]):]).max() > 0


# ================================================================ regression vs the former passes
def passes_to_chain(passes: list[dict]) -> list[dict]:
    """The documented migration: one l2_local step per former pass."""
    keys = {"method", "regressors", "target", "filter_len", "win_t", "win_x", "overlap_t",
            "overlap_x", "damping", "damping_floor", "l1_iters", "l1_eps", "max_gain",
            "max_energy_ratio", "gain_mode", "extra_damping"}
    out = []
    for i, ps in enumerate(passes):
        params = {k: v for k, v in ps.items() if k in keys}
        params["regressors"] = [r.replace("previous", "model")
                                for r in ps.get("regressors", ["pred"])]
        st = {"step": "l2_local", "params": params,
              "domain": {"offset": "common_offset"}.get(ps.get("domain", "shot"), "shot")}
        zk = {k: ps[k] for k in ("tmin", "tmax", "hmin", "hmax") if ps.get(k) is not None}
        if zk:
            first_data = i == 0 and ps.get("target", "data") == "data"
            st["zone"] = {**zk, "taper_t": ps.get("zone_taper_t", 0.1),
                          "taper_h": ps.get("zone_taper_h", 200.0),
                          "outside": "zero" if first_data else "model"}
        out.append(st)
    return out


REGRESSION = {
    # the recommended configuration (zoned common-offset passes, gain cap, two predictions)
    "recommended": [
        {"domain": "offset", "regressors": ["pred"], "filter_len": 0.06, "win_x": 24,
         "max_gain": 1.2, "tmax": 1.6, "zone_taper_t": 0.2},
        {"domain": "offset", "regressors": ["pred", "predict@vert"], "filter_len": 0.04,
         "win_x": 32, "max_gain": 1.2, "extra_damping": 100.0, "tmin": 1.4, "zone_taper_t": 0.2}],
    "cascade": [{"win_t": 2.0, "win_x": 36},
                {"target": "residual", "win_t": 0.4, "win_x": 16}],
    "previous_hilbert": [{"win_t": 1.0},
                         {"regressors": ["previous", "previous:hilbert"], "domain": "offset"}],
    "l1_caps_zone": [{"method": "l1", "max_energy_ratio": 0.9, "gain_mode": "each",
                      "max_gain": 1.5, "hmin": 300.0, "zone_taper_h": 100.0}],
}


@pytest.mark.parametrize("case", sorted(REGRESSION))
def test_regression_against_former_passes(chain_run, case):
    passes = REGRESSION[case]
    cfg = _cfg(chain_run, chain=passes_to_chain(passes))
    adapt.run(cfg, variant=f"reg_{case}")
    r = StageReader(cfg, f"adapt@reg_{case}")
    g = Geometry.from_dict(StageReader(cfg, "ingest").json("geometry.json"))
    target = _arr(StageReader(cfg, "direct"), "data")
    preds = {"pred": _arr(StageReader(cfg, "predict"), "pred"),
             "predict@vert": _arr(StageReader(cfg, "predict@vert"), "pred")}
    ref, per_pass = legacy_matched(passes, target, preds, g.offsets, g.dt, g.t0)
    new = _arr(r, "matched")
    scale = np.abs(ref).max()
    err = np.abs(new - ref).max() / scale
    print(f"{case}: max |new - legacy| / max |legacy| = {err:.2e} "
          f"(bitwise: {np.array_equal(new, ref)})")
    assert err <= 1e-6, err
    for k, pp in enumerate(per_pass):
        d = r.json("chain.json")[k]["dir"]
        assert np.abs(_arr(r, f"{d}/matched") - pp).max() <= 1e-6 * scale


def test_wavelet_step_alone_and_after_l2_global_with_qc(chain_run):
    """Integration: wavelet_unary_wiener alone and after l2_global on the layer survey,
    QC per step, one row per step."""
    from srme.stages import qc
    alone = _cfg(chain_run, chain=[{"step": "wavelet_unary_wiener", "params": {"max_lag": 0.008}}])
    adapt.run(alone, variant="wav")
    both = _cfg(chain_run, chain=[{"step": "l2_global", "params": {"filter_len": 0.04}},
                                  {"step": "wavelet_unary_wiener"}])
    adapt.run(both, variant="glob_wav")
    c = layer_cfg(*chain_run, adapt=both.to_dict()["adapt"],
                  qc={"compare": ["adapt@wav", "adapt@glob_wav"], "figures": False})
    qc.run(c, variant="wav")
    m = StageReader(c, "qc@wav").json("metrics.json")
    rows = m["chains"]["adapt@glob_wav"]["rows"]
    assert [x["step"] for x in rows] == ["l2_global", "wavelet_unary_wiener"]
    res_alone = m["regions"]["centre"]["adapt@wav"]["residual_multiples"][-1][-1]
    print(f"layer residual: wavelet alone {res_alone:.3f}; l2_global {rows[0]['residual_multiples']:.3f}"
          f" -> + wavelet {rows[1]['residual_multiples']:.3f}")
    # regularised defaults (mu_rel 1, min_dof_ratio 30): measured 0.259 alone and
    # 0.359 -> 0.255 after l2_global (unregularised: 0.051 / 0.056). The layer has no
    # primaries below the mute, so only the correction capability shows here.
    assert res_alone < 0.3
    assert rows[1]["residual_multiples"] < rows[0]["residual_multiples"]
    d = np.load(StageReader(c, "adapt@glob_wav").path / "01_wavelet_unary_wiener" / "diagnostics.npz")
    assert d["gain_p50"].shape == (LAYER["nshot"], 20) and d["band_centres_hz"].shape == (LAYER["nshot"], 20)


@pytest.mark.parametrize("chain", [
    ["l2_global", "wavelet_unary_wiener", "curvelet_separation"],
    ["l2_global", "curvelet_match"]])
def test_curvelet_chains_with_qc(chain_run, chain):
    """Integration on the layer survey with QC per step. The layer's multiples and
    primaries are flat-ish and similar in dip, so this checks plumbing and that the
    curvelet step does not undo the linear match, not its directional advantage
    (tests/test_curvelet.py)."""
    from srme.stages import qc
    params = {"l2_global": {"filter_len": 0.04}, "wavelet_unary_wiener": {},
              "curvelet_separation": {"patch": [36, 256]}, "curvelet_match": {"patch": [36, 256]}}
    name = "c_" + "_".join(s.split("_")[-1] for s in chain)
    cfg = _cfg(chain_run, chain=[{"step": s, "params": params[s]} for s in chain])
    adapt.run(cfg, variant=name)
    c = layer_cfg(*chain_run, adapt=cfg.to_dict()["adapt"],
                  qc={"compare": [f"adapt@{name}"], "figures": False})
    qc.run(c, variant=name)
    rows = StageReader(c, f"qc@{name}").json("metrics.json")["chains"][f"adapt@{name}"]["rows"]
    assert [r["step"] for r in rows] == chain
    print(f"{name}: " + ", ".join(f"{r['step']} {r['residual_multiples']:.3f}" for r in rows))
    # measured with the regularised defaults: 0.359 -> 0.255 -> 0.043 and 0.359 -> 0.171
    # (unregularised: 0.012 and 0.100). Primary damage cannot be judged here: almost
    # nothing of gh survives the QC mute on this fixture
    limit = {"curvelet_separation": 0.06, "curvelet_match": 0.2}[chain[-1]]
    assert rows[-1]["residual_multiples"] < limit


def test_empty_chain_passes_the_prediction_through(chain_run):
    cfg = _cfg(chain_run, chain=[])
    adapt.run(cfg, variant="nostep")
    r = StageReader(cfg, "adapt@nostep")
    pred = _arr(StageReader(cfg, "predict"), "pred")
    assert np.array_equal(_arr(r, "matched"), pred)
    assert r.json("chain.json") == []
    fs = _arr(StageReader(cfg, "ingest"), "fs")
    assert np.allclose(_arr(r, "demult"), fs - pred, atol=1e-6 * np.abs(fs).max())


def test_channel_subset_equals_full_run_on_those_channels(chain_run):
    """adapt.channels in common-offset sections: the selected channels are matched
    exactly as in the full run, the others keep the prediction; qc.channels restricts
    every metric to those traces."""
    from srme.stages import qc
    chain = [{"step": "l2_local", "domain": "common_offset",
              "params": {"filter_len": 0.04, "win_x": 4}}]
    full = _cfg(chain_run, chain=chain)
    adapt.run(full, variant="co_full")
    sub = _cfg(chain_run, chain=chain, channels=[1, 4])
    adapt.run(sub, variant="co_sub")
    mf = _arr(StageReader(full, "adapt@co_full"), "matched")
    ms = _arr(StageReader(sub, "adapt@co_sub"), "matched")
    pred = _arr(StageReader(full, "predict"), "pred")
    assert np.array_equal(ms[:, [0, 3]], mf[:, [0, 3]])
    others = [1, 2] + list(range(4, pred.shape[1]))
    assert np.array_equal(ms[:, others], pred[:, others])
    assert StageReader(sub, "adapt@co_sub").json("adapt_qc.json")["channels"] == [1, 4]
    c = layer_cfg(*chain_run, adapt=sub.to_dict()["adapt"],
                  qc={"compare": ["adapt@co_full", "adapt@co_sub"], "figures": False,
                      "channels": [1, 4], "errors": {"channels": [1, 4]}})
    qc.run(c, variant="co_sub")
    m = StageReader(c, "qc@co_sub").json("metrics.json")
    a = m["regions"]["all"]
    assert m["channels"] == [1, 4]
    assert a["adapt@co_sub"]["residual_multiples"] == a["adapt@co_full"]["residual_multiples"]
    assert [r["d_residual"] for r in m["paired"]["rows"]] == [0.0]
    gate = m["gate"]["adapt@co_sub"][0]
    assert gate["domain"] == "common_offset"
    with pytest.raises(cfgmod.ConfigError):
        _cfg(chain_run, chain=chain, channels=[0])


def test_parallel_gathers_are_identical_to_serial(chain_run):
    """adapt.workers > 1 (process pool over gathers) gives bit-identical outputs and
    diagnostics for every step type, and the same QC gate."""
    from srme.stages import qc
    chain = [{"step": "l2_global", "params": {"filter_len": 0.04}},
             {"step": "l2_local", "params": {"filter_len": 0.04}},
             {"step": "l1_match", "domain": "common_offset"},
             {"step": "wavelet_unary_wiener"},
             {"step": "curvelet_match", "params": {"patch": [36, 256]}},
             {"step": "curvelet_separation", "params": {"patch": [36, 256]}}]
    assert {c["step"] for c in chain} == set(steps.REGISTRY) - {"scale_test"}
    runs = {}
    for nw in (1, 3):
        cfg = _cfg(chain_run, chain=chain, workers=nw)
        adapt.run(cfg, variant=f"w{nw}")
        runs[nw] = StageReader(cfg, f"adapt@w{nw}")
    for spec in runs[1].json("chain.json"):
        d = spec["dir"]
        a, b = (np.load(runs[n].path / d / "matched.npy") for n in (1, 3))
        assert np.array_equal(a, b), d
        da, db = (np.load(runs[n].path / d / "diagnostics.npz") for n in (1, 3))
        assert sorted(da.files) == sorted(db.files)
        for k in da.files:
            assert np.array_equal(da[k], db[k], equal_nan=True), (d, k)
    gates = {}
    for nw in (1, 3):
        c = layer_cfg(*chain_run, adapt={"chain": chain, "workers": nw},
                      qc={"compare": ["adapt@w1"], "figures": False, "per_step": False,
                          "errors": {"enabled": False}, "paired": {"enabled": False}})
        qc.run(c, variant=f"gate_w{nw}")
        gates[nw] = StageReader(c, f"qc@gate_w{nw}").json("metrics.json")["gate"]
    assert gates[1] == gates[3]
