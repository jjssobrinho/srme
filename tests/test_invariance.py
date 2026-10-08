"""Invariance tests: a local estimator with one window covering the whole gather must
equal its global counterpart, and the identity-pulling regularisation (mu_rel) must
reduce to the model at its limit."""

import numpy as np
import pytest

from srme.adapt import matching
from srme.adapt.steps import Ctx, build_params, run_step
from srme.adapt.steps import curvelet as cv
from srme.adapt.transforms import LogGaborFrame
from srme.wavelet import ricker

DT = 0.004
NTR, NT = 40, 300
OFF = 25.0 * np.arange(NTR)
CTX = Ctx(DT, 0.0, OFF, -OFF, 0 * OFF)


def events(evs, f0=20.0):
    t = DT * np.arange(NT)
    out = np.zeros((NTR, NT))
    for t0, v, a in evs:
        for i, ti in enumerate(np.sqrt(t0 ** 2 + (OFF / v) ** 2)):
            out[i] += a * ricker(t - ti, f0)
    return out


MULT = events([(0.4, 1500, 1.0), (0.8, 1500, -0.7)])
PRIM = events([(0.5, 2200, 0.8), (0.9, 2600, 0.6)], f0=25.0)
D = (PRIM + 0.9 * np.roll(MULT, 1, axis=1)).astype(np.float32)
M = MULT.astype(np.float32)
M2 = np.roll(MULT, -2, axis=1).astype(np.float32)


def run(name, d, m, aux=None, **kw):
    ctx = Ctx(DT, 0.0, OFF, -OFF, 0 * OFF, aux=aux or {})
    return run_step(name, d, m, ctx, build_params(name, kw))


# ================================================================ L2
@pytest.mark.parametrize("regs,mu", [(["model"], 0.0), (["model", "predict@two"], 0.0), (["model"], 0.3)])
def test_l2_local_one_window_equals_l2_global(regs, mu):
    """One window covering the gather, uniform weights, no damping floor: same filter."""
    aux = {"predict@two": M2}
    common = {"filter_len": 0.04, "damping": 1e-3, "regressors": regs, "mu_rel": mu}
    mg, _, dg = run("l2_global", D, M, aux, **common)
    ml, _, dl = run("l2_local", D, M, aux, **common, win_x=NTR, win_t=NT * DT, taper="none",
                    damping_floor=0.0)
    assert dl["filters"].shape[:2] == (1, 1)
    assert np.abs(ml - mg).max() <= 1e-5 * np.abs(mg).max()
    assert np.allclose(dl["filters"][0, 0].reshape(dg["filters"].shape), dg["filters"], atol=1e-5)


def test_l2_hann_taper_breaks_the_invariance():
    """Documents the cause found on the real data: with the default Hann estimation
    weights, one window is a weighted fit and differs from the global filter."""
    mg, _, _ = run("l2_global", D, M, filter_len=0.04)
    ml, _, _ = run("l2_local", D, M, filter_len=0.04, win_x=NTR, win_t=NT * DT, damping_floor=0.0)
    assert np.abs(ml - mg).max() > 1e-3 * np.abs(mg).max()


@pytest.mark.parametrize("name,kw", [("l2_global", {}), ("l2_local", {"win_x": 16, "win_t": 0.4})])
def test_l2_ridge_limit_is_identity(name, kw):
    m, _, _ = run(name, D, M, filter_len=0.04, mu_rel=1e8, **kw)
    assert np.abs(m - M).max() < 1e-5 * np.abs(M).max()


# ================================================================ wavelet
def test_wavelet_one_window_equals_per_scale_global_gain():
    m, _, d = run("wavelet_unary_wiener", D, M, taper="box", n_periods=1e6, n_traces=2 * NTR,
                  mu_rel=0.0, min_dof_ratio=None, diag_full=True)
    fr = LogGaborFrame(NT, DT)
    cD, cM = fr.analysis(D), fr.analysis(M)
    out = cM.copy()
    for k in range(1, fr.nbands - 1):
        a = np.sum(cD[k, :, :NT] * np.conj(cM[k, :, :NT])) / np.sum(np.abs(cM[k, :, :NT]) ** 2)
        assert np.allclose(d["a_full"][k], a, rtol=1e-5, atol=1e-6), fr.labels[k]
        out[k] = a * cM[k]
    assert np.abs(m - fr.synthesis(out)).max() < 1e-5 * np.abs(m).max()


def test_wavelet_regularisation_limits():
    a0, _, d0 = run("wavelet_unary_wiener", (0.7 * M).astype(np.float32), M, mu_rel=0.0)
    live = d0["energy_model"] > 1e-6 * d0["energy_model"].max()
    live[[0, -1]] = False
    assert np.allclose(d0["gain_p50"][live], 0.7, atol=1e-4)
    m, _, d = run("wavelet_unary_wiener", D, M, mu_rel=1e8)
    assert np.abs(m - M).max() < 1e-5 * np.abs(M).max()            # mu -> inf: model unchanged
    _, _, dc = run("wavelet_unary_wiener", D, 1e-3 * M, max_gain=1.5)
    assert np.nanmax(dc["gain_p95"]) <= 1.5 + 1e-6


def test_wavelet_dof_windows_reported():
    _, _, d = run("wavelet_unary_wiener", D, M, min_dof_ratio=20.0, n_traces=9)
    w, r, capped = d["window_s"][1:-1], d["dof_ratio"][1:-1], d["dof_capped"][1:-1]
    assert np.all(np.diff(w) <= 1e-6)                  # higher bands: shorter windows
    assert np.all((r >= 20.0 * 0.95) | capped), (r, capped)
    assert capped[0] and not capped[-1]                 # 3 Hz cannot reach 20 in a 1.2 s record


# ================================================================ curvelet_match
def test_curvelet_match_one_window_equals_per_wedge_global_gain():
    m, _, d = run("curvelet_match", D, M, patch=[NTR, NT], taper="box", n_wavelengths=1e6,
                  neighbours_angle=0, mu_rel=0.0)
    fr = cv.frame((NTR, NT), 5, 8, True)
    cD, cM = fr.analysis(D), fr.analysis(M)
    num = np.sum(cD * np.conj(cM), axis=(1, 2))
    den = np.sum(np.abs(cM) ** 2, axis=(1, 2))
    gk = np.where(den > 0, num / np.where(den > 0, den, 1), 0)
    expect = fr.synthesis(gk[:, None, None] * cM)
    assert np.abs(m - expect).max() < 1e-5 * np.abs(m).max()
    live = den > 1e-6 * den.max()
    assert np.allclose(d["gain_mean"][live], np.abs(gk[live]), rtol=1e-4)


def test_curvelet_match_regularisation_limit():
    m, _, _ = run("curvelet_match", D, M, mu_rel=1e8)
    assert np.abs(m - M).max() < 1e-5 * np.abs(M).max()


def test_curvelet_dof_windows_reported():
    _, _, d = run("curvelet_match", D, M, min_dof_ratio=20.0, patch=[NTR, 256])
    sel = d["adapted"]
    r, w, capped = d["dof_ratio"][sel], d["window_samples"][sel], d["dof_capped"][sel]
    assert np.all(w >= 3) and np.all(np.isfinite(r))
    assert np.all((r >= 20.0 * 0.95) | capped), (r, capped)
    assert not capped.all()


# ================================================================ l1_match
def test_l1_global_equals_l1_local_one_window():
    a, _, _ = run("l1_match", D, M, filter_len=0.04)
    b, _, _ = run("l1_match", D, M, filter_len=0.04, scope="local", win_x=NTR, win_t=NT * DT,
                  taper="none", damping_floor=0.0)
    assert np.abs(a - b).max() <= 1e-6 * np.abs(a).max()


def test_l1_global_robust_to_sparse_primaries_where_l2_is_not():
    """Strong isolated spikes (sparse 'primaries', 20x the model rms) bias the global L2
    filter; the L1 fit ignores them."""
    rng = np.random.default_rng(5)
    spikes = np.zeros((NTR, NT))
    idx = rng.choice(NTR * NT, NTR * NT // 100, replace=False)
    spikes.flat[idx] = 20 * np.std(MULT) * rng.choice([-1, 1], len(idx))
    data = (0.8 * MULT + spikes).astype(np.float32)
    m2, _, _ = run("l2_global", data, M, filter_len=0.04)
    m1, _, _ = run("l1_match", data, M, filter_len=0.04, l1_iters=20)
    e2, e1 = np.linalg.norm(m2 - 0.8 * MULT), np.linalg.norm(m1 - 0.8 * MULT)
    print(f"multiple error: l2_global {e2 / np.linalg.norm(0.8 * MULT):.3f}, l1 {e1 / np.linalg.norm(0.8 * MULT):.3f}")
    assert e1 < 0.3 * e2


def test_l1_ridge_limit_is_identity():
    m, _, _ = run("l1_match", D, M, filter_len=0.04, mu_rel=1e8)
    assert np.abs(m - M).max() < 1e-5 * np.abs(M).max()
