import numpy as np
import pytest

from srme import config as cfgmod
from srme import spectral
from srme.predict import operator as op
from srme.precond import datamatrix as dm
from srme.predict import srme
from srme.stages import operator as operator_step
from srme.stages import predict
from srme.store import StageReader
from srme.testing import layer
from srme.wavelet import ricker_spectrum


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def square_inner(n):
    return srme.Inner(nodes=np.arange(n), shot=np.arange(n), dx=1.0)


def random_reciprocal(rng, n, nf, radius, A):
    """Symmetric complex P0[f] with spectral radius of A P0 equal to ``radius``."""
    P0 = np.empty((nf, n, n), complex)
    for i in range(nf):
        X = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        X = X + X.T
        P0[i] = X * radius / np.max(np.abs(np.linalg.eigvals(A[i] * X)))
    return P0


# ---------------------------------------------------------------- data-matrix algebra
def test_one_pass_equals_APP_and_iterative_recovers_P0(rng):
    n, nf = 30, 5
    A = -(0.5 + rng.random(nf)) * np.exp(1j * rng.uniform(-1, 1, nf))
    P0 = random_reciprocal(rng, n, nf, 0.4, A)
    eye = np.eye(n)
    P = np.stack([P0[i] @ np.linalg.inv(eye - A[i] * P0[i]) for i in range(nf)])
    # the synthetic satisfies the SRME relation P - P0 = P0 A P, and P is symmetric
    assert np.allclose(P - P0, A[:, None, None] * P0 @ P, atol=1e-12 * np.abs(P).max())
    assert np.allclose(P, np.swapaxes(P, 1, 2), atol=1e-12 * np.abs(P).max())
    inner = square_inner(n)
    # (i) first-order prediction is A P P to machine precision
    M1 = srme.predict_block(P, A, inner)
    assert rel(M1, A[:, None, None] * P @ P) < 1e-13
    # one pass is only first-order accurate
    assert rel(M1, P - P0) > 1e-3
    # (ii) iterative SRME recovers P0
    P0_est, hist = srme.iterate(P, A, inner, niter=60, freq_block=2)
    assert rel(P0_est, P0) < 1e-10
    assert hist[-1] < hist[0]


def test_iterative_with_kx_operator(rng):
    """Same algebra with A applied along the inner axis (kx operator): the
    implicit matrix of apply_A must be the operator the iteration inverts."""
    n, nf = 24, 3
    nkx = op.kx_axis(n, 1.0, 2).size
    Akx = rng.standard_normal((nf, nkx)) + 1j * rng.standard_normal((nf, nkx))
    Amat = np.stack([srme.apply_A(np.eye(n)[None].astype(complex), Akx[i:i + 1])[0]
                     for i in range(nf)])                               # [f, n, n]
    P0 = np.empty((nf, n, n), complex)
    for i in range(nf):
        X = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        X = X + X.T
        P0[i] = X * 0.4 / np.max(np.abs(np.linalg.eigvals(Amat[i] @ X)))
    P = np.stack([P0[i] @ np.linalg.inv(np.eye(n) - Amat[i] @ P0[i]) for i in range(nf)])
    inner = square_inner(n)
    assert rel(srme.predict_block(P, Akx, inner), P @ Amat @ P) < 1e-12
    P0_est, _ = srme.iterate(P, Akx, inner, niter=60)
    assert rel(P0_est, P0) < 1e-10


def test_inner_grid_with_missing_shot():
    inner = srme.Inner.from_shots(np.array([10, 12, 14, 18]), 25.0)
    assert inner.dx == 50.0 and list(inner.nodes) == [10, 12, 14, 16, 18]
    assert list(inner.shot) == [0, 1, 2, -1, 3] and inner.missing == 1


# ---------------------------------------------------------------- frequency <-> time wrapper
def test_no_wraparound_with_padding(rng):
    n, ns = 5, 40
    p = rng.standard_normal((n, n, ns))
    p = p + np.swapaxes(p, 0, 1)
    ref = np.zeros((n, n, 2 * ns - 1))
    for r in range(n):
        for s in range(n):
            ref[r, s] = -sum(np.convolve(p[r, k], p[k, s]) for k in range(n))

    def predict_time(nfft):
        X = np.moveaxis(spectral.to_freq(p, nfft), -1, 0)               # [f, r, s]
        A = -np.ones(X.shape[0], complex)
        M = srme.predict_block(X, A, square_inner(n))
        return spectral.to_time(np.moveaxis(M, 0, -1), nfft, nfft)

    nfft = spectral.nfft_for(ns, 2.0)
    m = predict_time(nfft)
    assert np.allclose(m[..., :2 * ns - 1], ref, atol=1e-10)
    assert np.allclose(m[..., 2 * ns - 1:], 0, atol=1e-10)
    # without padding the same product wraps around
    m_short = predict_time(ns)
    assert not np.allclose(m_short[..., :ns], ref[..., :ns], atol=1e-3)


# ---------------------------------------------------------------- 1D water-layer reverberation
def test_1d_water_layer_reverberation():
    """Plane wave, spike source, no ghosts: P0 = R z^T, A = -1,
    P = P0 / (1 + P0) = sum_n (-1)^(n-1) R^n z^(nT)."""
    R, T, ns = 0.6, 50, 400
    nfft = spectral.nfft_for(ns)
    n_max = (ns - 1) // T
    p0 = np.zeros(ns)
    p0[T] = R
    p = np.zeros(ns)
    for n in range(1, n_max + 1):
        p[n * T] = (-1) ** (n - 1) * R**n
    X = spectral.to_freq(p, nfft)[:, None, None]
    A = -np.ones(len(X), complex)
    inner = square_inner(1)
    m1 = spectral.to_time(srme.predict_block(X, A, inner)[:, 0, 0], nfft, ns)
    expect = np.zeros(ns)
    for n in range(2, n_max + 1):
        expect[n * T] = (n - 1) * (-1) ** (n - 1) * R**n      # one pass: (n-1) x true
    assert np.allclose(m1, expect, atol=1e-12)
    assert m1[2 * T] == pytest.approx(-R**2)                     # first order exact
    bins = np.arange(len(X))
    P0, _ = srme.iterate(X, A, inner, 40,
                         window=lambda Z: srme.window_time(Z, nfft, bins, ns))
    p0_est = spectral.to_time(P0[:, 0, 0], nfft, ns)
    assert np.allclose(p0_est, p0, atol=1e-8)


# ---------------------------------------------------------------- 2D operator vs analytic layer
@pytest.mark.parametrize("f", [8.0, 15.0, 25.0])
def test_kx_operator_exact_on_analytic_water_layer(f):
    """P - P0 = P0 A P with A = -dx 2ikz / (S [2i sin(kz d)]^2), S = 1, direct wave
    excluded, flat layer H = 450 m, R = 0.5, d = 7.5 m, dx = 25 m."""
    dx, L, d = 25.0, 30000.0, 7.5
    x = np.arange(-L, L + dx / 2, dx)
    taper = np.clip((L - np.abs(x)) / 5000, 0, 1)
    fa = np.array([f])
    P = (layer.field(x, fa, part="primaries") + layer.field(x, fa, part="multiples"))[:, 0]
    kx = op.kx_axis(len(x), dx, 2)
    A = op.kx_operator(fa, kx, np.ones(1), d, dx, eps=1e-12, band=(0, 0, 100, 100))
    Av = op.vertical_operator(fa, np.ones(1), d, dx, eps=1e-12, band=(0, 0, 100, 100))
    AP = srme.apply_A((P * taper)[None, :, None], A)[0, :, 0]
    APv = (P * taper * Av[0])
    for h in (0.0, 1000.0, 2500.0):
        P0_left = layer.field(h - x, fa, part="primaries")[:, 0]
        m_true = layer.field([h], fa, part="multiples")[0, 0]
        assert abs(np.sum(P0_left * AP) / m_true - 1) < 2e-3
        if h == 0:
            assert abs(np.sum(P0_left * APv) / m_true - 1) < 1e-2
    # the causal ghost form would be off by a 10 ms shift: check it is not what we use
    assert np.allclose(op.ghost_sym(1.0, d), 2j * np.sin(d))


def test_source_calibration_recovers_scale_and_delay():
    dt, ns, nfft = 0.004, 876, 1760
    offs = 150 + 25 * np.arange(40)
    bins, f = spectral.freq_bins(nfft, dt, 0, 60)
    for s_true, delay in [(3.7e4, 0.0), (2.0, 0.02)]:
        S = lambda ff: s_true * ricker_spectrum(ff, 18.0) * np.exp(-2j * np.pi * ff * delay)
        F = np.zeros((len(offs), nfft // 2 + 1), complex)
        fa = np.fft.rfftfreq(nfft, dt)
        F[:, 1:] = S(fa[1:]) * op.direct_field(offs[:, None], fa[None, 1:], 7.5)
        direct = np.fft.irfft(F, n=nfft)[:, :ns]
        cal = op.calibrate_source(direct, offs, dt, nfft, bins, 7.5)
        assert cal["delay_s"] == pytest.approx(delay, abs=5e-4)
        if delay == 0:
            assert cal["ricker_scale"] == pytest.approx(s_true, rel=1e-3)
            assert cal["misfit_ricker"] < 1e-2
        assert cal["misfit_estimated"] < 1e-2


def test_band_taper():
    f = np.array([0, 2, 3.5, 5, 30, 55, 57.5, 60, 70])
    t = op.band_taper(f, (2, 5, 55, 60))
    assert t[0] == 0 and t[1] == 0 and t[3] == 1 and t[4] == 1 and t[5] == 1
    assert 0 < t[2] < 1 and 0 < t[6] < 1 and t[7] == 0 and t[8] == 0


# ---------------------------------------------------------------- stage, analytic survey
from conftest import LAYER as _L, PRE, layer_cfg, run_steps  # noqa: E402

NSHOT, NCHAN, NS, DT, S_TRUE = _L["nshot"], _L["nchan"], _L["ns"], _L["dt"], _L["s_true"]


def _cfg(root, data_dir, operator=None, predict=None):
    return layer_cfg(root, data_dir, operator=operator, predict=predict)


def _predict(cfg):
    """Rerun the two prediction steps (operator, predict) in the shared run."""
    operator_step.run(cfg, force=True)
    predict.run(cfg, force=True)


def _central_fit(r_pred, r_ing, name="pred"):
    """Fit prediction to the true multiples on central shots, t >= 1.1 s."""
    pred = np.asarray(r_pred.array(name))[NSHOT // 2 - 4:NSHOT // 2 + 4, :, 275:]
    mult = np.asarray(r_ing.array("mult"))[NSHOT // 2 - 4:NSHOT // 2 + 4, :, 275:]
    p, m = pred.ravel().astype(float), mult.ravel().astype(float)
    return float(p @ m / np.sqrt((p @ p) * (m @ m))), float(p @ m / (p @ p))


@pytest.fixture(scope="module")
def layer_run(tmp_path_factory, layer_survey):
    """Preconditioning steps once; each test reruns only operator + predict (--force)."""
    root = tmp_path_factory.mktemp("runs")
    run_steps(_cfg(root, layer_survey), PRE)
    return root


def test_predict_stage_on_analytic_layer(layer_run, layer_survey):
    cfg = _cfg(layer_run, layer_survey, operator={"angles": "kx"})
    _predict(cfg)
    r = StageReader(cfg, "predict")
    ri = StageReader(cfg, "ingest")
    opj = StageReader(cfg, "operator").json("operator.json")
    cal = opj["calibration"]
    assert cal["ricker_scale"] == pytest.approx(S_TRUE, rel=0.02)
    assert abs(cal["delay_s"]) < 1e-3
    pred = r.array("pred")
    assert pred.shape == (NSHOT, NCHAN, NS)
    corr, scal = _central_fit(r, ri)
    assert corr > 0.93, corr               # one pass (measured 0.953)
    assert 0.7 < scal < 0.9, scal          # one pass over-predicts higher orders (0.79)
    qc = r.json("prediction_qc.json")
    assert qc["fit_to_mult"]["time_corr"] > 0.8
    assert (r.path / "prediction.su").exists()


def test_predict_stage_scalar_operator_is_phase_correct(layer_run, layer_survey):
    cfg = _cfg(layer_run, layer_survey, operator={"type": "scalar"})
    _predict(cfg)
    corr, scal = _central_fit(StageReader(cfg, "predict"), StageReader(cfg, "ingest"))
    assert corr > 0.7 and scal > 0, (corr, scal)


def test_predict_stage_iterative_and_vertical(layer_run, layer_survey):
    cfg = _cfg(layer_run, layer_survey, operator={"angles": "vertical"},
               predict={"iterations": 3})
    _predict(cfg)
    r = StageReader(cfg, "predict")
    ri = StageReader(cfg, "ingest")
    hist = r.json("prediction_qc.json")["iterations"]["relative_update"]
    assert len(hist) == 3 and hist[-1] < hist[0]
    corr, scal = _central_fit(r, ri)
    assert corr > 0.98, corr               # iterative: higher orders right (measured 0.996)
    assert 0.9 < scal < 1.1, scal
    assert r.array("p0").shape == (NSHOT, NCHAN, NS)


def test_edge_taper_weights_and_effect(rng):
    inner = srme.Inner.from_shots(np.arange(10, 50), 25.0)
    assert inner.weight is None
    t = inner.with_edge_taper(250.0)
    w = t.weight
    assert w[0] == 0 and w[-1] == 0 and np.all(w[10:-10] == 1)
    assert np.all(np.diff(w[:11]) > 0) and np.allclose(w, w[::-1])
    assert np.array_equal(inner.with_edge_taper(0.0).weight, np.ones(40))
    # weights multiply the surface integral: with weight 1 the prediction is unchanged
    n, nf = 40, 2
    P = rng.standard_normal((nf, 60, n)) + 1j * rng.standard_normal((nf, 60, n))
    inner_sq = srme.Inner.from_shots(np.arange(10, 50), 25.0)
    A = np.full(nf, -0.3 + 0.1j)
    M0 = srme.predict_block(P, A, inner_sq)
    M1 = srme.predict_block(P, A, inner_sq.with_edge_taper(0.0))
    assert np.allclose(M0, M1)
    Mt = srme.predict_block(P, A, inner_sq.with_edge_taper(250.0))
    nodes = inner_sq.nodes
    ref = (P[:, :, inner_sq.shot] * w[None, None, :]) @ (A[:, None, None] * P[:, nodes, :])
    assert np.allclose(Mt, ref)


# ---------------------------------------------------------------- spatial anti-alias
def test_antialias_mask_bounds():
    dx, c = 25.0, 1500.0
    kx = op.kx_axis(240, dx, 2)
    f = np.array([20.0, 40.0, 48.0])
    m = op.antialias_mask(f, kx, dx, c, taper=0.1)
    k = 2 * np.pi * f / c
    kmax = np.minimum(k, 2 * np.pi / dx - k)
    w = 0.1 * np.pi / dx
    for i in range(len(f)):
        ak = np.abs(kx)
        assert np.all(m[i, ak >= kmax[i]] == 0)
        assert np.all(m[i, ak <= kmax[i] - w] == 1)
    # below c / (2 dx) = 30 Hz only the evanescent part is cut
    assert np.all(m[0, np.abs(kx) <= k[0] - w] == 1)


def test_antialias_removes_aliased_horizontal_wave():
    """A laterally invariant wave travelling horizontally (|kx| = k) at 40 Hz is
    aliased on a 25 m grid (true kx > pi/dx) and folds inside the propagating band;
    the plain operator passes it, the anti-alias mask removes it."""
    dx, c, f = 25.0, 1500.0, np.array([40.0])
    x = dx * np.arange(240)
    k = 2 * np.pi * f[0] / c
    v = np.exp(-1j * k * x) * np.hanning(240)                  # aliased: k > pi/dx
    kx = op.kx_axis(240, dx, 2)
    A = op.kx_operator(f, kx, np.ones(1), 7.5, dx, c, eps=1e-3, band=(0, 0, 100, 100))
    Am = A * op.antialias_mask(f, kx, dx, c)
    plain = srme.apply_A(v[None, :, None], A)[0, :, 0]
    masked = srme.apply_A(v[None, :, None], Am)[0, :, 0]
    assert np.linalg.norm(masked) < 1e-2 * np.linalg.norm(plain)
    # a near-vertical wave at the same frequency is untouched
    u = np.exp(-1j * 0.2 * k * x) * np.hanning(240)
    full = srme.apply_A(u[None, :, None], A)
    assert rel(srme.apply_A(u[None, :, None], Am), full) < 1e-4     # observed 5e-6


def test_offset_blend_algebra(rng):
    ngrid, n, nf = 60, 40, 3
    sg = np.arange(10, 50)
    inner = srme.Inner.from_shots(sg, 25.0)
    P = rng.standard_normal((nf, ngrid, n)) + 1j * rng.standard_normal((nf, ngrid, n))
    kx = op.kx_axis(n, 25.0, 2)
    An = rng.standard_normal((nf, len(kx))) + 0j
    Af = rng.standard_normal((nf, len(kx))) + 0j
    w = srme.offset_weights(ngrid, sg, 25.0, 200.0, 500.0)
    assert w[sg[5], 5] == 1 and w[sg[5] + 20, 5] == 0 and 0 < w[sg[5] + 14, 5] < 1
    B = srme.Blend(An, Af, w)
    Mb = srme.predict_block(P, B, inner)
    ref = w * srme.predict_block(P, An, inner) + (1 - w) * srme.predict_block(P, Af, inner)
    assert np.allclose(Mb, ref)
    # identical operators: blend == plain, also in the iteration
    Bs = srme.Blend(An * 1e-3, An * 1e-3, w)
    P0a, _ = srme.iterate(P, Bs, inner, 3)
    P0b, _ = srme.iterate(P, An * 1e-3, inner, 3)
    assert np.allclose(P0a, P0b)


# ---------------------------------------------------------------- MCG
from srme.predict import mcg as mcgmod  # noqa: E402


@pytest.mark.parametrize("kind", ["vertical", "kx", "blend", "taper"])
def test_mcg_contributions_sum_to_prediction(rng, kind):
    ngrid, n, nf = 50, 30, 4
    sg = np.arange(10, 40)
    inner = srme.Inner.from_shots(sg, 25.0)
    if kind == "taper":
        inner = inner.with_edge_taper(150.0)
    P = rng.standard_normal((nf, ngrid, n)) + 1j * rng.standard_normal((nf, ngrid, n))
    kx = op.kx_axis(n, 25.0, 2)
    if kind == "vertical" or kind == "taper":
        A = rng.standard_normal(nf) + 1j * rng.standard_normal(nf)
    elif kind == "kx":
        A = rng.standard_normal((nf, len(kx))) + 0j
    else:
        A = srme.Blend(rng.standard_normal((nf, len(kx))) + 0j,
                       rng.standard_normal((nf, len(kx))) + 0j,
                       srme.offset_weights(ngrid, sg, 25.0, 100.0, 300.0))
    M = srme.predict_block(P, A, inner)
    for r, s in [(5, 0), (20, 7), (33, 29)]:
        C = mcgmod.contributions(P, A, inner, r, s, freq_block=3)
        assert C.shape == (nf, len(inner.nodes))
        assert np.allclose(C.sum(axis=1), M[:, r, s], rtol=1e-10, atol=1e-10 * np.abs(M).max())


def test_mcg_stage_output(layer_run, layer_survey):
    from srme.io import su
    mid = NSHOT // 2
    cfg = _cfg(layer_run, layer_survey,
               predict={"mcg": [{"fldr": mid + 1, "channel": 1}, {"fldr": mid + 1, "channel": 30}]})
    operator_step.run(cfg, force=True)
    predict.run(cfg, variant="mcg")
    r = StageReader(cfg, "predict@mcg")
    arr = np.asarray(r.array("mcg"))
    nk = len(r.meta("mcg")["xk"])
    assert arr.shape == (2, nk, NS)
    info = r.json("mcg.json")
    for t in info["traces"]:
        assert t["stack_vs_pred_rel"] < 1e-4                     # stack == predicted trace
    # stationary point: for the near-offset trace the strongest late event of the MCG
    # trace at the bounce point (midpoint) arrives with the stacked first multiple
    t = info["traces"][0]
    xk = np.asarray(r.meta("mcg")["xk"])
    kmid = int(np.argmin(np.abs(xk - t["midpoint"])))
    late = slice(int(1.0 / DT), None)
    stack = arr[0].sum(axis=0)
    assert abs(np.argmax(np.abs(arr[0, kmid, late])) - np.argmax(np.abs(stack[late]))) <= 5
    # SU: contributions with f2 = x_k, then the stacked trace (mark = 1)
    raw, data, f = su.read_su(r.path / "mcg.su")
    h = su.decode_headers(raw, f.byteorder)
    first = h["cdp"] == 1
    assert h["mark"][first][-1] == 1 and np.all(h["mark"][first][:-1] == 0)
    assert np.allclose(data[first][-1], stack, atol=1e-4 * np.abs(stack).max())
    assert np.allclose(h["f2"][first][:-1], xk[h["tracf"][first][:-1] - 1])
    assert np.all(h["fldr"] == mid + 1)
    # default: no MCG output
    assert cfgmod.Config().predict.mcg == []
    base = _cfg(layer_run, layer_survey)
    predict.run(base, variant="nomcg")
    assert not (StageReader(base, "predict@nomcg").path / "mcg.npy").exists()


def test_mcg_config_validation():
    with pytest.raises(cfgmod.ConfigError, match="one-pass"):
        cfgmod.from_dict({"predict": {"iterations": 2, "mcg": [{"fldr": 1, "channel": 1}]}})
    with pytest.raises(cfgmod.ConfigError, match="1-based"):
        cfgmod.from_dict({"predict": {"mcg": [{"fldr": 1, "channel": 0}]}})


# ---------------------------------------------------------------- aperture
from srme.predict import aperture as apmod  # noqa: E402


def test_aperture_weights():
    d = np.array([0, 500, 1300, 1400, 1500, 1600])
    w = apmod.weights(d, 1500.0, 200.0)
    assert w[0] == 1 and w[1] == 1 and w[2] == 1 and 0 < w[3] < 1 and w[4] == 0 and w[5] == 0
    assert np.allclose(apmod.weights(-d, 1500.0, 200.0), w)


def _aperture_case(rng, kind, missing_shot=False):
    ngrid, nf = 70, 3
    sg = np.arange(15, 55)
    if missing_shot:
        sg = np.delete(sg, 12)
    inner = srme.Inner.from_shots(sg, 25.0)
    n = len(sg)
    P = rng.standard_normal((nf, ngrid, n)) + 1j * rng.standard_normal((nf, ngrid, n))
    kx = op.kx_axis(len(inner.nodes), 25.0, 2)
    if kind == "vertical":
        A = rng.standard_normal(nf) + 1j * rng.standard_normal(nf)
    elif kind == "kx":
        A = rng.standard_normal((nf, len(kx))) + 0j
    else:
        A = srme.Blend(rng.standard_normal((nf, len(kx))) + 0j,
                       rng.standard_normal((nf, len(kx))) + 0j,
                       srme.offset_weights(ngrid, sg, 25.0, 100.0, 300.0))
    rows = np.array([5, 20, 33, 40, 60, 15])
    cols = np.array([0, 7, 12, 20, n - 1, 3])
    return P, A, inner, rows, cols


@pytest.mark.parametrize("kind", ["vertical", "kx", "blend"])
@pytest.mark.parametrize("missing_shot", [False, True])
def test_aperture_full_width_equals_matrix_product(rng, kind, missing_shot):
    P, A, inner, rows, cols = _aperture_case(rng, kind, missing_shot)
    M = srme.predict_block(P, A, inner)
    Mt = apmod.predict_traces(P, A, inner, rows, cols, 0.0, 25.0, half_width=1e5, taper=10.0,
                              freq_block=2, chunk=4)
    assert np.allclose(Mt, M[:, rows, cols].T, rtol=1e-10, atol=1e-10 * np.abs(M).max())


@pytest.mark.parametrize("kind", ["vertical", "kx", "blend"])
def test_aperture_equals_weighted_mcg_sum(rng, kind):
    P, A, inner, rows, cols = _aperture_case(rng, kind, missing_shot=True)
    hw, tp = 200.0, 75.0
    Mt = apmod.predict_traces(P, A, inner, rows, cols, 0.0, 25.0, hw, tp, freq_block=2, chunk=3)
    xk = 25.0 * inner.nodes
    node_of_shot = {int(sh): int(nd) for sh, nd in zip(inner.shot, inner.nodes) if sh >= 0}
    for i, (r, s) in enumerate(zip(rows, cols)):
        xm = 0.5 * (25.0 * r + 25.0 * node_of_shot[int(s)])
        wk = np.where(inner.shot >= 0, apmod.weights(xk - xm, hw, tp), 0.0)
        C = mcgmod.contributions(P, A, inner, int(r), int(s), 2, wk)
        assert np.allclose(Mt[i], C.sum(axis=1), rtol=1e-10, atol=1e-10 * np.abs(C).max())
        assert np.all(C[:, np.abs(xk - xm) >= hw] == 0)


def test_aperture_stage_on_analytic_layer(layer_run, layer_survey):
    """A 1.5 km aperture keeps the stationary zone on the analytic layer: the prediction
    is as good as with the full aperture; MCGs are zero outside the aperture."""
    mid = NSHOT // 2
    cfg = _cfg(layer_run, layer_survey, predict={"aperture": {"half_width": 1500.0, "taper": 300.0},
                                                 "mcg": [{"fldr": mid + 1, "channel": 10}]})
    full_cfg = _cfg(layer_run, layer_survey)               # full aperture, same operator
    _predict(full_cfg)
    base = _central_fit(StageReader(full_cfg, "predict"), StageReader(full_cfg, "ingest"))[0]
    predict.run(cfg, variant="ap1500")
    r = StageReader(cfg, "predict@ap1500")
    corr, _ = _central_fit(r, StageReader(cfg, "ingest"))
    assert corr >= base - 0.01, (corr, base)
    assert r.json("prediction_qc.json")["aperture"]["half_width"] == 1500.0
    meta = r.meta("mcg")
    t = meta["traces"][0]
    assert t["stack_vs_pred_rel"] < 1e-4
    xk = np.asarray(meta["xk"])
    far = np.abs(xk - t["midpoint"]) >= 1500.0
    assert np.all(np.asarray(r.array("mcg"))[0][far] == 0)


def test_aperture_config_validation():
    with pytest.raises(cfgmod.ConfigError, match="half_width > taper"):
        cfgmod.from_dict({"predict": {"aperture": {"half_width": 100.0, "taper": 200.0}}})
    with pytest.raises(cfgmod.ConfigError, match="one-pass"):
        cfgmod.from_dict({"predict": {"iterations": 1, "aperture": {"half_width": 1000.0}}})
    with pytest.raises(cfgmod.ConfigError, match="save_matrix"):
        cfgmod.from_dict({"predict": {"save_matrix": True, "aperture": {"half_width": 1000.0}}})


# ---------------------------------------------------------------- second pass (left factor)
def test_second_pass_with_exact_p0_gives_exact_multiples(rng):
    """P - P0 = P0 A P exactly: with the true P0 as left factor the 'prediction' is exact
    (no k-fold over-prediction of higher orders)."""
    n, nf = 24, 3
    A = -(0.5 + rng.random(nf)) * np.exp(1j * rng.uniform(-1, 1, nf))
    P0 = random_reciprocal(rng, n, nf, 0.5, A)
    P = np.stack([P0[i] @ np.linalg.inv(np.eye(n) - A[i] * P0[i]) for i in range(nf)])
    inner = square_inner(n)
    M2 = srme.predict_block(P, A, inner, Lb=P0)
    assert rel(M2, P - P0) < 1e-12
    assert rel(srme.predict_block(P, A, inner), P - P0) > 1e-2      # one pass is not exact


@pytest.mark.parametrize("kind", ["vertical", "kx", "blend"])
def test_left_factor_in_aperture_and_mcg(rng, kind):
    P, A, inner, rows, cols = _aperture_case(rng, kind)
    L = rng.standard_normal(P.shape) + 1j * rng.standard_normal(P.shape)
    M = srme.predict_block(P, A, inner, Lb=L)
    Mt = apmod.predict_traces(P, A, inner, rows, cols, 0.0, 25.0, 1e5, 10.0, 2, 4, L=L)
    assert np.allclose(Mt, M[:, rows, cols].T, rtol=1e-10, atol=1e-10 * np.abs(M).max())
    C = mcgmod.contributions(P, A, inner, int(rows[1]), int(cols[1]), 2, L=L)
    assert np.allclose(C.sum(axis=1), M[:, rows[1], cols[1]], rtol=1e-10,
                       atol=1e-10 * np.abs(M).max())


def test_second_pass_stage_on_analytic_layer(layer_run, layer_survey):
    """adapt -> nearoffset/datamatrix on the multiple-attenuated data -> predict with
    left = that data matrix: the over-prediction of the one-pass result is corrected."""
    from srme.cli import step_module
    root = layer_run
    cfg = _cfg(root, layer_survey)
    _predict(cfg)
    step_module("adapt").run(cfg, force=True)
    one_corr, one_scal = _central_fit(StageReader(cfg, "predict"), StageReader(cfg, "ingest"))
    c2 = layer_cfg(root, layer_survey, nearoffset={"input": "adapt"},
                   datamatrix={"input": "nearoffset@p2"},
                   predict={"left": "datamatrix@p2"})
    step_module("nearoffset").run(c2, variant="p2", force=True)
    step_module("datamatrix").run(c2, variant="p2", force=True)
    step_module("predict").run(c2, variant="p2", force=True)
    r = StageReader(c2, "predict@p2")
    assert r.json("prediction_qc.json")["left"] == "datamatrix@p2"
    assert "datamatrix@p2" in r.provenance["upstream"]
    corr, scal = _central_fit(r, StageReader(c2, "ingest"))
    print(f"one pass corr {one_corr:.3f} scale {one_scal:.3f} | second pass corr {corr:.3f} "
          f"scale {scal:.3f}")
    assert corr >= one_corr - 0.005
    assert abs(scal - 1) < abs(one_scal - 1)         # higher orders no longer over-predicted
    assert np.asarray(StageReader(cfg, "adapt").array("data")).shape == (NSHOT, NCHAN, NS)


def test_left_config_validation():
    with pytest.raises(cfgmod.ConfigError, match="exclusive"):
        cfgmod.from_dict({"predict": {"left": "datamatrix@p2", "iterations": 2}})
    with pytest.raises(cfgmod.ConfigError, match="not a step"):
        cfgmod.from_dict({"predict": {"left": "foo"}})


# ---------------------------------------------------------------- order-2 term
def test_order2_block_algebra(rng):
    n, nf = 20, 3
    P = rng.standard_normal((nf, n, n)) + 1j * rng.standard_normal((nf, n, n))
    A = rng.standard_normal(nf) + 1j * rng.standard_normal(nf)
    inner = square_inner(n)
    M1 = srme.predict_block(P, A, inner)
    M2 = srme.predict_block(P, A, inner, M1)
    ref = np.stack([P[i] @ (A[i] * P[i]) @ (A[i] * P[i]) for i in range(nf)])
    assert rel(M2, ref) < 1e-12


def test_order2_stage_and_joint_adapt(layer_run, layer_survey):
    """predict order 2 as a second regressor: adapt can scale the orders separately, so
    the residual is at least as good as with the order-1 prediction alone."""
    from conftest import LAYER as LY
    from srme.stages import adapt
    _predict(_cfg(layer_run, layer_survey))
    c2 = _cfg(layer_run, layer_survey, predict={"order": 2})
    predict.run(c2, variant="ord2", force=True)
    r2 = StageReader(c2, "predict@ord2")
    assert r2.json("prediction_qc.json")["order"] == 2
    res = {}
    for name, regs in (("o1", ["pred"]), ("o12", ["pred", "predict@ord2"])):
        c = layer_cfg(layer_run, layer_survey, adapt={"chain": [{"params": {"regressors": regs}}]})
        adapt.run(c, variant=name, force=True)
        r = StageReader(c, f"adapt@{name}")
        ri = StageReader(c, "ingest")
        n = LY["nshot"]
        sl = (slice(n // 2 - 4, n // 2 + 4), slice(None), slice(int(1.1 / LY["dt"]), None))
        gh, mult = np.asarray(ri.array("gh"))[sl], np.asarray(ri.array("mult"))[sl]
        res[name] = float(np.linalg.norm(np.asarray(r.array("demult"))[sl] - gh) / np.linalg.norm(mult))
    print(f"layer residual: order-1 only {res['o1']:.3f}, order 1 + 2 {res['o12']:.3f}")
    assert res["o12"] <= res["o1"] + 0.005


def test_order2_config_validation():
    with pytest.raises(cfgmod.ConfigError, match="order 2"):
        cfgmod.from_dict({"predict": {"order": 2, "aperture": {"half_width": 1000.0}}})
    with pytest.raises(cfgmod.ConfigError, match="order must be"):
        cfgmod.from_dict({"predict": {"order": 3}})


def test_order2_time_cut_prevents_wraparound(rng):
    """(P A P) A P with nfft = 2 ns: the 3-record product wraps around unless the first
    product is cut to the record length; with the cut, t < ns is exact."""
    n, ns = 4, 40
    p = rng.standard_normal((n, n, ns))
    p = p + np.swapaxes(p, 0, 1)
    ref = np.zeros((n, n, 3 * ns))
    for r in range(n):
        for s in range(n):
            for k in range(n):
                for j in range(n):
                    ref[r, s, :3 * ns - 2] += np.convolve(np.convolve(p[r, k], p[k, j]), p[j, s])
    nfft = spectral.nfft_for(ns, 2.0)
    bins = np.arange(nfft // 2 + 1)
    X = np.moveaxis(spectral.to_freq(p, nfft), -1, 0)
    A = np.ones(X.shape[0], complex)
    inner = square_inner(n)
    M1 = srme.predict_block(X, A, inner)
    raw = spectral.to_time(np.moveaxis(srme.predict_block(X, A, inner, M1), 0, -1), nfft, ns)
    assert not np.allclose(raw, ref[..., :ns], atol=1e-6 * np.abs(ref).max())   # wrapped
    srme.window_time(M1, nfft, bins, ns)
    cut = spectral.to_time(np.moveaxis(srme.predict_block(X, A, inner, M1), 0, -1), nfft, ns)
    assert np.allclose(cut, ref[..., :ns], atol=1e-9 * np.abs(ref).max())


# ---------------------------------------------------------------- ghosts off, 2.5D correction
def test_ghost_free_operator_identity():
    """For deghosted data P_dg = P / (g_s g_r) (per kx, 1D medium) the SRME relation holds
    with A_dg = A_ghosted * g_s * g_r = -dx 2ikz / S."""
    f = np.array([12.0, 30.0])
    kx = op.kx_axis(200, 25.0, 2)
    S = np.array([2.0 + 0.5j, 1.5 - 0.2j])
    ds, dr = 7.5, 9.0
    Ag = op.kx_operator(f, kx, S, (ds, dr), 25.0, eps=1e-14, band=(0, 0, 100, 100))
    An = op.kx_operator(f, kx, S, (ds, dr), 25.0, eps=1e-14, band=(0, 0, 100, 100), ghosts=False)
    k = 2 * np.pi * f[:, None] / 1500.0
    kz = np.sqrt(np.maximum(k**2 - kx[None, :] ** 2, 0))
    ok = (kz > 0.05 * k) & (kx[None, :] ** 2 < k**2)
    G = op.ghost_sym(kz, ds) * op.ghost_sym(kz, dr)
    assert np.allclose((Ag * G)[ok], An[ok], rtol=1e-8)
    assert np.allclose(An[ok], (-25.0 * 2j * kz / S[:, None])[ok], rtol=1e-8)
    Av = op.vertical_operator(f, S, (ds, dr), 25.0, eps=1e-14, band=(0, 0, 100, 100), ghosts=False)
    assert np.allclose(Av, -25.0 * 2j * k[:, 0] / S, rtol=1e-8)


def test_correction_25d_on_analytic_3d_layer():
    """3D point-source water layer on a line: the 2D surface sum misses the crossline
    stationary phase; the 2.5D correction restores the first-order multiple exactly at
    zero offset (phase -45 deg, w^-1/2, sqrt(2 pi sigma c), sigma = v t / 4)."""
    dt, nt, nfft = 0.004, 600, 4096
    dx, L, d, v = 25.0, 12000.0, 7.5, 1500.0
    x = np.arange(-L, L + dx / 2, dx)
    taper = np.clip((L - np.abs(x)) / 3000, 0, 1)
    f = np.fft.rfftfreq(nfft, dt)
    sel = (f > 0) & (f <= 60)
    S = ricker_spectrum(f[sel], 18.0)
    P = S * (layer.field(x, f[sel], part="primaries", dim=3)
             + layer.field(x, f[sel], part="multiples", dim=3))
    P0 = S * layer.field(x, f[sel], part="primaries", dim=3)
    Mt = np.zeros(len(f), complex)
    Mt[sel] = S * layer.field([0.0], f[sel], part="multiples", dim=3)[0]
    mtrue = np.fft.irfft(Mt, n=nfft)[:nt]
    A = op.kx_operator(f[sel], op.kx_axis(len(x), dx, 2), S, d, dx, v, eps=1e-6,
                       band=(2, 5, 55, 60))
    AP = srme.apply_A((P * taper[:, None]).T[:, :, None], A)[:, :, 0]
    Mp = np.zeros(len(f), complex)
    Mp[sel] = np.sum(P0[::-1].T * AP, axis=1)
    m2d = np.fft.irfft(Mp, n=nfft)[:nt]
    m25 = op.correction_25d(m2d, dt, v, nfft=nfft)
    t = dt * np.arange(nt)
    win = (t > 1.1) & (t < 1.4)

    def stats(m):
        a, b = m[win], mtrue[win]
        return a @ b / np.sqrt((a @ a) * (b @ b)), np.sqrt((a @ a) / (b @ b))

    c2, a2 = stats(m2d)
    c25, a25 = stats(m25)
    assert c2 < 0.8 and a2 < 0.05                       # uncorrected: 45 deg off, wrong scale
    assert c25 > 0.999 and abs(a25 - 1) < 0.02, (c25, a25)


@pytest.mark.parametrize("v25", [None, 1500.0])
@pytest.mark.parametrize("block", [1, 3, 50])
def test_gathers_to_time_blocks_equal_whole_line(rng, v25, block):
    """Shot blocks give the same traces as converting the whole line at once."""
    nfft, ns, dt, t0 = 64, 30, 0.004, 0.0
    bins = np.arange(2, 20)
    G = (rng.standard_normal((7, 4, len(bins)))
         + 1j * rng.standard_normal((7, 4, len(bins)))).astype(np.complex64)
    ref = spectral.to_time(G, nfft, ns, bins, t0, dt)
    if v25 is not None:
        ref = op.correction_25d(ref, dt, v25, t0, nfft)
    out = predict.gathers_to_time(G, nfft, ns, bins, t0, dt, v25, block=block)
    assert out.dtype == np.float32 and out.shape == (7, 4, ns)
    assert np.array_equal(out, ref.astype(np.float32))


def test_scalar_sign_flips_without_ghosts():
    from srme.stages import operator as opstage
    dmeta = {"freqs": [5.0, 10.0, 20.0], "freq_bins": [1, 2, 3], "nfft": 100,
             "shot_grid": [0, 1, 2, 3], "dx": 25.0}
    g = None
    on = cfgmod.from_dict({"operator": {"type": "scalar"}})
    off = cfgmod.from_dict({"operator": {"type": "scalar", "ghosts": False}})
    A_on, _, _ = opstage.build(on, dmeta, g, None, 1.0)
    A_off, _, info = opstage.build(off, dmeta, g, None, 1.0)
    assert np.allclose(A_off, -A_on) and info["ghosts"] is False


@pytest.fixture(scope="module")
def layer3d_run(tmp_path_factory):
    from conftest import LAYER as LY
    from srme.testing import layer as lay
    data = tmp_path_factory.mktemp("layer3d")
    lay.write_survey(data, LY["nshot"], LY["nchan"], LY["ns"], LY["dt"], LY["s_true"], dim=3)
    root = tmp_path_factory.mktemp("runs3d")
    from conftest import PRE, run_steps
    cfg = layer_cfg(root, data, dataset={"propagation": "3d"})
    run_steps(cfg, PRE + " operator")
    return root, data


def test_25d_stage_on_analytic_3d_survey(layer3d_run):
    root, data = layer3d_run
    cfg = layer_cfg(root, data, dataset={"propagation": "3d"})
    cal = StageReader(cfg, "operator").json("operator.json")["calibration"]
    assert cal["ricker_scale"] == pytest.approx(S_TRUE, rel=0.03)     # 3D direct field used
    predict.run(cfg, variant="c25")
    off = layer_cfg(root, data, dataset={"propagation": "3d"}, predict={"correction_25d": False})
    predict.run(off, variant="no25")
    r25, r0 = StageReader(cfg, "predict@c25"), StageReader(off, "predict@no25")
    assert r25.json("prediction_qc.json")["correction_25d"]["v"] == 1500.0
    assert "correction_25d" not in r0.json("prediction_qc.json")
    c25, s25 = _central_fit(r25, StageReader(cfg, "ingest"))
    c0, _ = _central_fit(r0, StageReader(cfg, "ingest"))
    print(f"3D survey: corr without 2.5D {c0:.3f}, with 2.5D {c25:.3f} (scale {s25:.3f})")
    assert c25 > 0.93 and c25 > c0 + 0.1
    assert 0.6 < s25 < 1.2                   # absolute amplitude restored (one pass)


def test_25d_and_ghost_config():
    assert cfgmod.from_dict({"dataset": {"propagation": "3d"}}).use_25d()
    assert not cfgmod.from_dict({}).use_25d()
    with pytest.raises(cfgmod.ConfigError, match="2.5D|correction_25d"):
        cfgmod.from_dict({"dataset": {"propagation": "3d"}, "predict": {"iterations": 2}})
    with pytest.raises(cfgmod.ConfigError, match="propagation"):
        cfgmod.from_dict({"dataset": {"propagation": "2.5d"}})


# ---------------------------------------------------------------- line extension
def test_extend_line_layout_and_replication():
    shot_grid = np.arange(10, 30, 2)                       # 10 shots, step 2 nodes
    ext = dm.extend_line(shot_grid, 40, 12.5, left=100.0, right=50.0)
    assert ext["n_left"] == 4 and ext["n_right"] == 2 and ext["step"] == 2
    sg = ext["shot_grid"]
    assert np.all(np.diff(sg) == 2) and sg[0] == 2 + ext["shift"] and ext["shift"] == 0
    assert ext["ngrid"] == 40 and sg[-1] == 32
    assert list(ext["data_shot"][:5]) == [0, 0, 0, 0, 0] and ext["data_shot"][-1] == 9
    # grid widened when virtual shots fall before node 0
    e2 = dm.extend_line(shot_grid, 40, 12.5, left=150.0, right=0.0)
    assert e2["shift"] == 2 and e2["shot_grid"][0] == 0 and e2["ngrid"] == 42
    # virtual columns hold the edge gather's traces, shifted with their node
    nfull = 5
    tf = np.ones((10, nfull), np.int8)
    src, flags = dm.build_index(ext["shot_grid"], ext["ngrid"], tf, -1, True, ext["data_shot"])
    g0 = ext["shot_grid"][0]
    j = np.arange(g0 + 1)                                  # receivers still on the grid
    assert np.array_equal(src[g0 - j, 0], j)               # traces of gather 0
    assert np.array_equal(src[ext["shot_grid"][5] - np.arange(nfull), 5], 1 * nfull + np.arange(nfull))
    # extension taper: 0 at the outer virtual shot, 1 on real shots
    cw = dm.extension_weights(ext["shot_grid"], ext["virtual"], 12.5, 50.0)
    assert cw[0] == 0 and np.all(cw[~ext["virtual"]] == 1) and 0 < cw[1] < 1
    wt = dm.entry_weights(cw, ext["shot_grid"], flags)
    assert wt.shape == flags.shape
    meas = flags[:, 0] == dm.MEASURED
    assert meas.any() and np.all(wt[meas, 0] == 0)        # own traces: own weight
    rec = np.flatnonzero(flags[:, 0] == dm.RECIP_MEASURED)
    col_of = {int(n): i for i, n in enumerate(ext["shot_grid"])}
    assert np.allclose(wt[rec, 0], cw[[col_of[int(r)] for r in rec]])   # provider's weight


def test_line_extension_on_analytic_layer(layer_run, layer_survey):
    """Flat layer: replicating the edge gathers is exact, so the edge shots (bounce
    points beyond the first shot) are predicted much better; the centre is unchanged."""
    from srme.stages import datamatrix as dm_step
    base = _cfg(layer_run, layer_survey)
    _predict(base)
    ext = layer_cfg(layer_run, layer_survey,
                    datamatrix={"extend_left": 1000.0, "extend_right": 1000.0},
                    operator={"input": "datamatrix@ext"},
                    predict={"input": "datamatrix@ext", "operator": "operator@ext"})
    dm_step.run(ext, variant="ext", force=True)
    operator_step.run(ext, variant="ext", force=True)
    predict.run(ext, variant="ext", force=True)
    meta = StageReader(ext, "datamatrix@ext").json("datamatrix.json")
    assert meta["extension"]["n_left"] > 0 and meta["extension"]["n_right"] > 0
    ri = StageReader(ext, "ingest")
    mult = np.asarray(ri.array("mult"))[:, :, 275:].astype(float)

    def fit(r, sl):
        p = np.asarray(r.array("pred"))[sl, :, 275:].astype(float).ravel()
        m = mult[sl].ravel()
        return float(p @ m / np.sqrt((p @ p) * (m @ m)))
    r0, r1 = StageReader(base, "predict"), StageReader(ext, "predict@ext")
    edge = slice(0, 4)
    assert fit(r1, edge) > fit(r0, edge) + 0.05, (fit(r0, edge), fit(r1, edge))
    mid = slice(NSHOT // 2 - 4, NSHOT // 2 + 4)
    assert fit(r1, mid) >= fit(r0, mid) - 0.005
