import numpy as np
import pytest
from scipy.signal import fftconvolve

from conftest import LAYER, PREDICT, layer_cfg, run_steps
from srme import config as cfgmod
from srme.adapt import matching
from srme.adapt import patches as windows
from srme.adapt import zone
from srme.stages import adapt
from srme.store import StageReader
from srme.wavelet import ricker

DT = 0.004


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def bandlimited(rng, ntr, nt, f0=25.0):
    w = ricker(DT * (np.arange(41) - 20), f0)
    return np.stack([np.convolve(rng.standard_normal(nt), w, mode="same") for _ in range(ntr)])


def conv(m, f_lags):
    """Reference implementation of y(t) = sum_l f[l] m(t - l)."""
    L = (len(f_lags) - 1) // 2
    full = fftconvolve(m, f_lags[None, :], axes=1)
    return full[:, L:L + m.shape[1]]


# ---------------------------------------------------------------- windows
@pytest.mark.parametrize("n,length,overlap", [(500, 125, 0.5), (500, 125, 0.0), (37, 16, 0.5),
                                              (114, 16, 0.75), (10, 40, 0.5), (1, 5, 0.5)])
def test_partition_of_unity(n, length, overlap):
    w = windows.make(n, length, overlap)
    assert np.allclose(w.norm.sum(axis=0), 1.0, atol=1e-14)
    for i in range(len(w)):
        a, b = w.starts[i], w.stops[i]
        assert np.all(w.raw[i, a:b] > 0)
        assert np.all(w.raw[i, :a] == 0) and np.all(w.raw[i, b:] == 0)
    assert w.starts[0] == 0 and w.stops[-1] == n


# ---------------------------------------------------------------- blending exactness
def test_identity_filters_reconstruct_exactly(rng):
    m = rng.standard_normal((37, 300))
    p = matching.Params(half_len=5, win_t=64, win_x=8)
    wt, wx = windows.make(300, 64), windows.make(37, 8)
    filt = np.zeros((len(wx), len(wt), 11))
    filt[..., 5] = 1.0
    assert np.allclose(matching.blend(m, filt, p, wt, wx), m, atol=1e-12)


def test_shared_filter_equals_global_convolution(rng):
    m = rng.standard_normal((20, 256))
    f = rng.standard_normal(9)
    p = matching.Params(half_len=4, win_t=50, win_x=7)
    wt, wx = windows.make(256, 50), windows.make(20, 7)
    filt = np.broadcast_to(f, (len(wx), len(wt), 9))
    assert np.allclose(matching.blend(m, filt, p, wt, wx), conv(m, f), atol=1e-12)
    assert np.allclose(matching.apply(m, f), conv(m, f), atol=1e-12)


# ---------------------------------------------------------------- filter recovery
def test_known_filter_recovery(rng):
    """M_true = f * M_pred + noise: every window recovers f. The prediction is white
    so the filter is identifiable at all frequencies (with a band-limited
    prediction only the in-band part of f is determined)."""
    m = rng.standard_normal((32, 600))
    f_true = np.zeros(11)
    f_true[2:9] = [0.05, -0.2, 0.6, 1.3, 0.4, -0.15, 0.05]     # lags -3..3 inside -5..5
    d = conv(m, f_true)
    d += 1e-3 * np.std(d) * rng.standard_normal(d.shape)
    p = matching.Params(half_len=5, win_t=125, win_x=16, damping=1e-6)
    matched, filt = matching.match_gather(d, m, p)
    for ix in range(filt.shape[0]):
        for it in range(filt.shape[1]):
            assert rel(filt[ix, it], f_true) < 0.02, (ix, it)
    assert rel(matched, conv(m, f_true)) < 0.01
    g = matching.estimate(d, m, 5, damping=1e-6)
    assert rel(g, f_true) < 0.01


def test_orthogonal_primaries_are_untouched(rng):
    """Primaries orthogonal to every lag of the prediction (single window, no
    damping): the subtraction removes exactly f * m and leaves p intact."""
    m = bandlimited(rng, 8, 400)
    f_true = np.array([0.1, -0.3, 0.9, 0.5, -0.2])
    L = 2
    X = matching.lagged(m, L).reshape(-1, 2 * L + 1)
    p0 = bandlimited(rng, 8, 400, f0=30.0).ravel()
    p = (p0 - X @ np.linalg.lstsq(X, p0, rcond=None)[0]).reshape(m.shape)
    d = p + conv(m, f_true)
    prm = matching.Params(half_len=L, win_t=400, win_x=8, damping=0.0, damping_floor=0.0)
    wt = windows.Windows(np.array([0]), np.array([400]), np.ones((1, 400)), np.ones((1, 400)))
    wx = windows.Windows(np.array([0]), np.array([8]), np.ones((1, 8)), np.ones((1, 8)))
    matched, filt = matching.match_gather(d, m, prm, wt, wx)
    assert rel(filt[0, 0], f_true) < 1e-8
    assert rel(d - matched, p) < 1e-8


def _events(offsets, nt, events, f0=20.0):
    t = DT * np.arange(nt)
    out = np.zeros((len(offsets), nt))
    for t0, v, a in events:
        tx = np.sqrt(t0**2 + (offsets / v) ** 2)
        out += a * ricker(t[None, :] - tx[:, None], f0)
    return out


def _leakage_case(prim_events, mult_events, p):
    """Returns (primary damage, residual multiples without primaries, total residual).
    primary damage = rms(matched(prim + mult) - matched(mult)) / rms(prim): the part of
    the matched prediction that exists only because primaries were in the window."""
    offs = 150 + 25 * np.arange(64)
    nt = 750
    prim = _events(offs, nt, prim_events)
    mult = _events(offs, nt, mult_events)
    distort = np.array([0.0, 0.3, 0.0, 0.0, 0.6, -0.2, 0.0])         # phase change
    pred = np.roll(conv(mult, distort), 2, axis=1)                    # + 8 ms
    m_all, _ = matching.match_gather(prim + mult, pred, p)
    m_clean, _ = matching.match_gather(mult, pred, p)
    damage = float(np.linalg.norm(m_all - m_clean) / np.linalg.norm(prim))
    capability = rel(m_clean, mult)
    total = float(np.linalg.norm(prim + mult - m_all - prim) / np.linalg.norm(mult))
    return damage, capability, total


MULT = [(1.2, 1500, -1.0), (1.8, 1500, 0.8), (2.4, 1520, -0.6)]


def test_primary_leakage_separated_events():
    """Primaries more than a window away from any multiple: no leakage."""
    p = matching.Params(half_len=7, win_t=125, win_x=32, damping=1e-3)
    damage, capability, total = _leakage_case([(0.5, 2000, 0.8)], MULT, p)
    assert damage < 0.02, damage
    assert capability < 0.05 and total < 0.06, (capability, total)


def test_primary_leakage_crossing_events():
    """Hard case: primaries crossing the multiples inside the same windows, separable
    only by moveout (like the channel-1 peg-legs). Thresholds stated in DESIGN.md:
    damage < 15 % with 32-trace windows (observed ~12 %), and it must shrink with
    wider windows (more equations per filter coefficient)."""
    prim = [(1.25, 2600, 0.8), (1.6, 2900, -0.6), (2.2, 3200, 0.7)]
    d16, _, _ = _leakage_case(prim, MULT, matching.Params(half_len=7, win_t=125, win_x=16))
    d32, cap, total = _leakage_case(prim, MULT, matching.Params(half_len=7, win_t=125, win_x=32))
    assert d32 < 0.15, d32
    assert d32 < d16
    assert cap < 0.05 and total < 0.15, (cap, total)


# ---------------------------------------------------------------- stage
@pytest.fixture(scope="module")
def adapt_run(tmp_path_factory, layer_survey):
    """Prediction chain once (plus a vertical-operator prediction variant); each test
    runs adapt variants on top of it."""
    root = tmp_path_factory.mktemp("adapt")
    cfg = layer_cfg(root, layer_survey)
    run_steps(cfg, PREDICT)
    from srme.cli import step_module
    v = layer_cfg(root, layer_survey, operator={"angles": "vertical"},
                  predict={"operator": "operator@vert"})
    step_module("operator").run(v, variant="vert")
    step_module("predict").run(v, variant="vert")
    return root, layer_survey


def _adapt(adapt_run, name, **adapt_section):
    root, data = adapt_run
    cfg = layer_cfg(root, data, adapt=adapt_section)
    adapt.run(cfg, variant=name)
    return cfg, StageReader(cfg, f"adapt@{name}")


def _residual(cfg, r):
    ri = StageReader(cfg, "ingest")
    n = LAYER["nshot"]
    sl = (slice(n // 2 - 4, n // 2 + 4), slice(None), slice(int(1.1 / LAYER["dt"]), None))
    gh, mult = np.asarray(ri.array("gh"))[sl], np.asarray(ri.array("mult"))[sl]
    return float(np.linalg.norm(np.asarray(r.array("demult"))[sl] - gh) / np.linalg.norm(mult))


def _diag(r, step_dir):
    return np.load(r.path / step_dir / "diagnostics.npz")


def test_adapt_stage_on_analytic_layer(adapt_run):
    cfg, r = _adapt(adapt_run, "single")
    ri = StageReader(cfg, "ingest")
    n, c = LAYER["nshot"], LAYER["nchan"]
    for name in ("matched", "demult", "00_l2_local/matched", "00_l2_local/p_est"):
        assert r.array(name).shape == (n, c, LAYER["ns"])
    fs = np.asarray(ri.array("fs"))
    demult = np.asarray(r.array("demult"))
    assert np.allclose(demult + np.asarray(r.array("matched")), fs, atol=1e-4 * np.abs(fs).max())
    after = _residual(cfg, r)
    print(f"layer residual multiples after adapt: {after:.3f}")
    assert after < 0.12, after              # measured 0.092 (one pass + L2 adapt)
    filt = _diag(r, "00_l2_local")["filters"]
    assert filt.shape[0] == n and filt.shape[3] == 1 and filt.shape[-1] % 2 == 1
    assert (r.path / "demult.su").exists() and (r.path / "matched.su").exists()
    assert r.json("chain.json")[0]["params"]["regressors"] == ["model"]


def test_adapt_two_regressors_hilbert(adapt_run):
    """model and its 90-degree rotation fitted jointly: a superset of the single fit."""
    cfg1, r1 = _adapt(adapt_run, "single_ref")
    cfg2, r2 = _adapt(adapt_run, "hilbert",
                      chain=[{"params": {"regressors": ["model", "model:hilbert"]}}])
    assert _diag(r2, "00_l2_local")["filters"].shape[3] == 2
    assert _residual(cfg2, r2) <= _residual(cfg1, r1) + 0.01


def test_adapt_cascade_residual_step(adapt_run):
    """Step 0: long windows (global-like match); step 1: short windows on its residual,
    added to step 0's matched multiples."""
    cfg, r = _adapt(adapt_run, "cascade", chain=[
        {"name": "global", "params": {"win_t": 2.0, "win_x": 36}},
        {"name": "local", "params": {"target": "residual", "win_t": 0.4, "win_x": 16}}])
    m0, m1 = np.asarray(r.array("00_l2_local/matched")), np.asarray(r.array("01_l2_local/matched"))
    assert np.array_equal(np.asarray(r.array("matched")), m1)
    assert _residual(cfg, r) < 0.12
    s = r.json("chain.json")
    assert [p["name"] for p in s] == ["global", "local"]
    assert s[1]["rms_p_est"] <= s[0]["rms_p_est"] * 1.001
    assert not np.array_equal(m0, m1)


def test_adapt_model_regressor_and_offset_domain(adapt_run):
    """Step 1 re-matches step 0's matched multiples ('model') in common-offset
    sections; the final matched prediction is step 1's."""
    cfg, r = _adapt(adapt_run, "prev", chain=[
        {"params": {"win_t": 1.0}},
        {"domain": "common_offset", "params": {"regressors": ["model"], "win_x": 24}}])
    assert np.allclose(r.array("matched"), r.array("01_l2_local/matched"))
    assert _diag(r, "01_l2_local")["filters"].shape[0] == LAYER["nchan"]   # per channel
    assert r.json("chain.json")[1]["domain"] == "common_offset"
    assert _residual(cfg, r) < 0.2


def test_adapt_second_prediction_regressor(adapt_run):
    """Two predictions (kx and vertical operators) as joint regressors."""
    cfg, r = _adapt(adapt_run, "two_preds",
                    chain=[{"params": {"regressors": ["model", "predict@vert"]}}])
    assert "predict@vert" in r.provenance["upstream"]
    assert _diag(r, "00_l2_local")["filters"].shape[3] == 2
    assert _residual(cfg, r) < 0.12


def test_adapt_chain_config_validation():
    E = cfgmod.ConfigError
    with pytest.raises(E, match="transform"):
        cfgmod.from_dict({"adapt": {"chain": [{"params": {"regressors": ["model:sqrt"]}}]}})
    with pytest.raises(E, match="not a step"):
        cfgmod.from_dict({"adapt": {"chain": [{"params": {"regressors": ["foo@bar"]}}]}})
    with pytest.raises(E, match="'previous' is now 'model'"):
        cfgmod.from_dict({"adapt": {"chain": [{"params": {"regressors": ["previous"]}}]}})
    with pytest.raises(E, match="unknown adapt step"):
        cfgmod.from_dict({"adapt": {"chain": [{"step": "l3_magic"}]}})
    with pytest.raises(E, match="domain"):
        cfgmod.from_dict({"adapt": {"chain": [{"domain": "cmp"}]}})
    with pytest.raises(E, match="unknown key"):
        cfgmod.from_dict({"adapt": {"chain": [{"step": "l2_global", "params": {"win_x": 3}}]}})
    with pytest.raises(E, match="replaced by adapt.chain"):
        cfgmod.from_dict({"adapt": {"passes": [{}]}})
    with pytest.raises(E, match="at least one"):
        cfgmod.from_dict({"adapt": {"chain": []}})
    with pytest.raises(E, match="water_depth"):
        cfgmod.from_dict({"adapt": {"chain": [{"protect": {}}]}})
    with pytest.raises(E, match="fmax must exceed"):
        cfgmod.from_dict({"adapt": {"chain": [{"band": {"fmin": 30, "fmax": 10}}]}})
    # a residual step may come first (residual of the raw prediction)
    cfgmod.from_dict({"adapt": {"chain": [{"params": {"target": "residual"}}]}})


def test_l1_robust_to_sparse_outliers(rng):
    """Sparse large residuals (5 % of samples, 20x rms) bias L2 but not L1."""
    m = rng.standard_normal((32, 600))
    f_true = np.zeros(11)
    f_true[2:9] = [0.05, -0.2, 0.6, 1.3, 0.4, -0.15, 0.05]
    d = conv(m, f_true)
    mask = rng.random(d.shape) < 0.05
    d[mask] += 20 * np.std(d) * rng.standard_normal(mask.sum())
    err = {}
    for norm in ("l2", "l1"):
        p = matching.Params(half_len=5, win_t=125, win_x=16, damping=1e-6, norm=norm,
                            l1_eps=0.01, l1_iters=20)
        _, filt = matching.match_gather(d, m, p)
        err[norm] = np.median([rel(filt[i, j], f_true) for i in range(filt.shape[0])
                               for j in range(filt.shape[1])])
    assert err["l1"] < 0.01, err             # observed ~0.002
    assert err["l2"] > 0.2, err              # observed ~0.65


def test_l1_exact_model_recovers_filter(rng):
    m = rng.standard_normal((16, 400))
    f_true = np.array([0.0, -0.2, 1.0, 0.4, 0.0])
    p = matching.Params(half_len=2, win_t=100, win_x=8, damping=1e-8, damping_floor=0.0,
                        norm="l1")
    matched, filt = matching.match_gather(conv(m, f_true), m, p)
    assert all(rel(filt[i, j], f_true) < 1e-4 for i in range(filt.shape[0])
               for j in range(filt.shape[1]))


def test_l1_strong_primaries_not_worse_than_l2():
    """Primaries 6x stronger than the multiples, crossing them: L1 total residual
    below L2 (observed 0.60 vs 0.64 with eps = 0.03) and no extra primary damage."""
    prim = [(1.25, 2600, 4.8), (1.6, 2900, -3.6), (2.2, 3200, 4.2)]
    d2, _, t2 = _leakage_case(prim, MULT, matching.Params(half_len=7, win_t=125, win_x=32))
    d1, _, t1 = _leakage_case(prim, MULT, matching.Params(half_len=7, win_t=125, win_x=32,
                                                          norm="l1"))
    assert t1 < t2, (t1, t2)
    assert d1 <= d2 * 1.05, (d1, d2)


def test_adapt_stage_l1(adapt_run):
    cfg, r = _adapt(adapt_run, "l1", chain=[{"params": {"method": "l1"}}])
    assert r.json("chain.json")[0]["params"]["method"] == "l1"
    after = _residual(cfg, r)
    print(f"layer residual multiples after L1 adapt: {after:.3f}")
    assert after < 0.2, after


# ---------------------------------------------------------------- zones, caps, subtraction weight
def test_max_gain_caps_amplification(rng):
    """Prediction 100x too weak: unconstrained LS amplifies it ~100x; max_gain 2 caps the
    matched rms per window at 2x the prediction."""
    m = bandlimited(rng, 32, 500)
    d = conv(m, np.array([0.0, 1.0, 0.0])) + 0.0
    weak = 0.01 * m
    p = matching.Params(half_len=3, win_t=125, win_x=16)
    free, _ = matching.match_gather(d, weak, p)
    assert np.linalg.norm(free) > 50 * np.linalg.norm(weak)
    st: dict = {}
    pc = matching.Params(half_len=3, win_t=125, win_x=16, max_gain=2.0)
    capped, _ = matching.match_gather(d, weak, pc, stats=st)
    assert np.linalg.norm(capped) <= 2.0 * np.linalg.norm(weak) * 1.01
    assert st["capped_gain"] == st["windows"] > 0


def test_max_energy_ratio_limits_subtraction(rng):
    """Data = strong primaries correlated by chance with a strong prediction (no real
    multiple): the guard keeps the matched energy below ratio x data energy."""
    m = bandlimited(rng, 32, 500)
    d = 0.3 * m + bandlimited(rng, 32, 500)                  # partially correlated "primaries"
    st: dict = {}
    p = matching.Params(half_len=3, win_t=125, win_x=16, max_energy_ratio=0.1)
    out, _ = matching.match_gather(d, m, p, stats=st)
    assert np.linalg.norm(out) <= 0.1 * np.linalg.norm(d) * 1.05
    assert st["capped_energy"] > 0


def test_zone_weights_and_ramps():
    Z = zone.weights([300.0, 550.0, 700.0], 750, 0.004, tmin=1.0, tmax=2.0, hmin=500.0,
                     taper_t=0.2, taper_h=100.0)
    t = 0.004 * np.arange(750)
    assert np.all(Z[0] == 0)                                  # below hmin
    assert np.all(Z[2, (t >= 1.2) & (t <= 1.8)] == 1)
    assert np.all(Z[2, t <= 1.0] == 0) and np.all(Z[2, t >= 2.0] == 0)
    assert 0 < Z[1, 375] < 1                                   # inside the offset ramp


def test_adapt_zone_scale_and_caps_stage(adapt_run):
    cfg, base = _adapt(adapt_run, "zbase")
    m_base = np.asarray(base.array("matched"))
    # zone 1.0-1.6 s only: zero outside, unchanged in the zone's full-weight part
    cfg, r = _adapt(adapt_run, "zone", chain=[{"zone": {"tmin": 1.0, "tmax": 1.6, "taper_t": 0.1,
                                                         "outside": "zero"}}])
    m = np.asarray(r.array("matched"))
    dt = LAYER["dt"]
    assert np.all(m[:, :, : int(1.0 / dt)] == 0) and np.all(m[:, :, int(1.6 / dt) + 1:] == 0)
    sl = slice(int(1.15 / dt), int(1.45 / dt))
    assert np.allclose(m[:, :, sl], m_base[:, :, sl], atol=1e-6 * np.abs(m_base).max())
    # outside: model (default) keeps the incoming model (here the raw prediction)
    cfg, rm = _adapt(adapt_run, "zone_m", chain=[{"zone": {"tmin": 1.0, "tmax": 1.6, "taper_t": 0.1}}])
    pred = np.asarray(StageReader(cfg, "predict").array("pred"))
    mm = np.asarray(rm.array("matched"))
    assert np.array_equal(mm[:, :, : int(1.0 / dt)], pred[:, :, : int(1.0 / dt)])
    # two steps: second (zoned, data target) replaces the first only inside its zone
    cfg, r2 = _adapt(adapt_run, "zone2", chain=[{}, {"zone": {"tmin": 1.0, "tmax": 1.6},
                                                     "params": {"win_x": 12}}])
    m2, p0 = np.asarray(r2.array("matched")), np.asarray(r2.array("00_l2_local/matched"))
    assert np.allclose(m2[:, :, : int(1.0 / dt)], p0[:, :, : int(1.0 / dt)])
    # subtraction weight
    cfg, r3 = _adapt(adapt_run, "s08", subtract_scale=0.8)
    fs = np.asarray(StageReader(cfg, "ingest").array("fs"))
    assert np.allclose(np.asarray(r3.array("matched")), 0.8 * m_base, atol=1e-5 * np.abs(m_base).max())
    assert np.allclose(np.asarray(r3.array("demult")), fs - 0.8 * m_base, atol=1e-4 * np.abs(fs).max())
    # caps are reported per step
    cfg, r4 = _adapt(adapt_run, "cap", chain=[{"params": {"max_gain": 0.5}}])
    s4 = r4.json("chain.json")[0]["diagnostics"]
    assert s4["windows_capped_gain"]["sum"] > 0
    assert s4["windows"]["sum"] >= s4["windows_capped_gain"]["sum"]


def test_zone_and_cap_validation():
    with pytest.raises(cfgmod.ConfigError, match="tmax must exceed"):
        cfgmod.from_dict({"adapt": {"chain": [{"zone": {"tmin": 2.0, "tmax": 1.0}}]}})
    with pytest.raises(cfgmod.ConfigError, match="max_gain"):
        cfgmod.from_dict({"adapt": {"chain": [{"params": {"max_gain": 0}}]}})
    with pytest.raises(cfgmod.ConfigError, match="subtract_scale"):
        cfgmod.from_dict({"adapt": {"subtract_scale": -1}})


def test_gain_mode_each_caps_every_regressor(rng):
    """Second regressor 100x too weak but needed by the data: 'total' lets its filter
    grow (total output stays near the first regressor's level); 'each' caps it."""
    m1 = bandlimited(rng, 32, 500)
    m2 = bandlimited(rng, 32, 500)
    d = m1 + m2
    weak2 = 0.01 * m2
    for mode, expect_big in (("total", True), ("each", False)):
        p = matching.Params(half_len=3, win_t=125, win_x=16, max_gain=2.0, gain_mode=mode)
        _, f = matching.match_gather(d, [m1, weak2], p)
        out2 = matching.blend(weak2, f[:, :, 1, :], p)
        big = np.linalg.norm(out2) > 10 * np.linalg.norm(weak2)
        assert big == expect_big, mode
        if mode == "each":
            assert np.linalg.norm(out2) <= 2.0 * np.linalg.norm(weak2) * 1.01


def test_extra_damping_shrinks_secondary_filters(rng):
    m1 = bandlimited(rng, 32, 500)
    m2 = bandlimited(rng, 32, 500)
    d = m1 + 0.3 * m2 + 0.5 * bandlimited(rng, 32, 500)
    norms = []
    for xd in (1.0, 100.0, 1e4):
        p = matching.Params(half_len=3, win_t=125, win_x=16, extra_damping=xd, damping=1e-2)
        _, f = matching.match_gather(d, [m1, m2], p)
        norms.append(np.linalg.norm(f[:, :, 1, :]))
    assert norms[0] > norms[1] > norms[2]
    # the first regressor's damping is unchanged
    p1 = matching.Params(half_len=3, win_t=125, win_x=16, damping=1e-2)
    pX = matching.Params(half_len=3, win_t=125, win_x=16, damping=1e-2, extra_damping=50.0)
    assert np.allclose(matching.match_gather(d, m1, p1)[0], matching.match_gather(d, m1, pX)[0])


def test_gain_mode_validation():
    with pytest.raises(cfgmod.ConfigError, match="gain_mode"):
        cfgmod.from_dict({"adapt": {"chain": [{"params": {"gain_mode": "sum"}}]}})
    with pytest.raises(cfgmod.ConfigError, match="extra_damping"):
        cfgmod.from_dict({"adapt": {"chain": [{"params": {"extra_damping": 0}}]}})
