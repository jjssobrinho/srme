"""Curvelet steps (docs/THEORY.md section 12): the wedge frame (real and complex,
odd/even padded sizes), patching, curvelet_match and curvelet_separation on
directional synthetics with known answers."""

import numpy as np
import pytest

from srme import config as cfgmod
from srme.adapt.steps import Ctx, build_params, run_step
from srme.adapt.steps import curvelet as cv
from srme.adapt.transforms import WedgeFrame
from srme.wavelet import ricker

DT = 0.004
NTR, NT = 64, 512
OFF = 25.0 * np.arange(NTR)
CTX = Ctx(DT, 0.0, OFF, -OFF, 0 * OFF)
T = DT * np.arange(NT)


def linear(t0s, slope_ms, amps, f0=22.0):
    """Linear events t = t0 + slope * trace (ms per trace)."""
    out = np.zeros((NTR, NT))
    for t0, a in zip(t0s, amps):
        for i in range(NTR):
            out[i] += a * ricker(T - (t0 + slope_ms * 1e-3 * i), f0)
    return out


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a, float) - b) / np.linalg.norm(b))


def run(name, D, M, **kw):
    return run_step(name, np.asarray(D, np.float32), np.asarray(M, np.float32), CTX,
                    build_params(name, kw))


# directional case: primaries dip +4 ms/trace; multiples in two dip families (-3 and
# +1 ms/trace) crossing the primaries and each other at the same times. The prediction
# error differs by dip (family A 1.15x and 4 ms late, B 0.85x and 4 ms early), so no
# single (or windowed) filter can fit it where the families overlap.
PRIM = linear([0.5, 0.9, 1.3], 4.0, [1.0, -0.8, 0.7])
MULT_A = linear([0.9, 1.3, 1.7], -3.0, [1.0, 0.8, -0.9])
MULT_B = linear([0.7, 1.1, 1.5], 1.0, [0.9, -0.7, 0.8])
DATA = PRIM + MULT_A + MULT_B
PRED = 1.15 * np.roll(MULT_A, 1, axis=1) + 0.85 * np.roll(MULT_B, -1, axis=1)


# ================================================================ frame
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("shape", [(37, 300), (64, 256), (20, 51), (120, 876)])
def test_wedge_frame_tight_adjoint_both_modes(rng, shape, complex_):
    fr = WedgeFrame(shape, 5, 8, complex_=complex_)
    seismic = np.zeros(shape)
    ev = linear([0.3, 0.8], 2.0, [1.0, -0.6])
    n0, n1 = min(shape[0], NTR), min(shape[1], NT)
    seismic[:n0, :n1] = ev[:n0, :n1]
    for x in (rng.standard_normal(shape), seismic):
        c = fr.analysis(x)
        assert np.iscomplexobj(c) == complex_
        assert np.abs(fr.synthesis(c) - x).max() < 1e-12 * max(1.0, np.abs(x).max())
        assert np.sum(np.abs(c) ** 2) == pytest.approx(np.sum(x ** 2), rel=1e-10)
    V = rng.standard_normal(c.shape) + (1j * rng.standard_normal(c.shape) if complex_ else 0)
    assert np.real(np.vdot(c, V)) == pytest.approx(np.sum(x * fr.synthesis(V)), rel=1e-10)


def test_wedge_layout_and_dips():
    fr = WedgeFrame((64, 256), 5, 8, complex_=True)
    assert fr.nwedges == len(fr.layout) == 1 + 8 + 8 + 16 + 16
    dips = [w["dip_deg"] for w in fr.layout if w["scale"] == 1]
    assert dips[0] == 0.0 and min(dips) > -90 and max(dips) <= 90
    # a -0.75 sample/trace event (-3 ms/trace) puts its energy near +37 degrees
    c = fr.analysis(linear([0.3], -3.0, [1.0])[:, :256])
    e = np.sum(np.abs(c) ** 2, axis=(1, 2))
    k = int(np.argmax(e[1:])) + 1
    assert abs(fr.layout[k]["dip_deg"] - np.rad2deg(np.arctan(0.75))) < 360 / 16


def test_patching_is_exact_for_identity_operators():
    """Patches + partition-of-unity blend: g = 1 (D = M, no regularisation) returns M,
    and a zero threshold (M = 0) keeps all of D as primaries."""
    m, _, _ = run("curvelet_match", PRED, PRED, mu_rel=0.0, patch=[24, 128],
                  neighbours_angle=0)
    assert np.abs(m - PRED).max() < 1e-5 * np.abs(PRED).max()
    m, pe, _ = run("curvelet_separation", DATA, 0 * DATA, patch=[24, 128])
    assert np.abs(m).max() < 1e-5 * np.abs(DATA).max()


# ================================================================ curvelet_match
def test_curvelet_match_recovers_per_dip_gains():
    """Data multiples = 0.8 x family A + 1.3 x family B, prediction A + B: the gains per
    wedge recover 0.8 and 1.3 by dip; linear 1D steps cannot (one filter for both)."""
    Dm = 0.8 * MULT_A + 1.3 * MULT_B
    pred = MULT_A + MULT_B
    m, _, d = run("curvelet_match", Dm, pred, mu_rel=0.0)          # the estimator itself
    dip, g, E, sc = d["wedge_dip_deg"], d["gain_mean"], d["energy_model"], d["wedge_scale"]

    def gain(lo, hi):
        s = (dip >= lo) & (dip <= hi) & (sc > 0)
        return float(np.sum(g[s] * E[s]) / np.sum(E[s]))
    print(f"per-dip gains: A {gain(25, 50):.3f} (0.8), B {gain(-25, -5):.3f} (1.3); "
          f"multiple error {rel(m, Dm):.3f}")
    assert gain(25, 50) == pytest.approx(0.8, abs=0.02)        # measured 0.803
    assert gain(-25, -5) == pytest.approx(1.3, abs=0.03)       # measured 1.294
    assert rel(m, Dm) < 0.07                                   # measured 0.049
    res = {n: rel(run(n, Dm, pred, **kw)[0], Dm) for n, kw in
           (("l2_local", {"filter_len": 0.02, "win_t": 0.4, "win_x": 32}), ("wavelet_unary_wiener", {}))}
    print(f"linear steps, multiple error: {res}")                # measured 0.215, 0.103
    assert rel(m, Dm) < 0.6 * min(res.values())


def test_curvelet_match_regularisation_limits():
    _, _, d = run("curvelet_match", 0.7 * PRED, PRED, mu_rel=0.0)
    live = d["adapted"] & (d["energy_model"] > 1e-6 * d["energy_model"].max())
    assert np.allclose(d["gain_mean"][live], 0.7, atol=1e-4)
    m, _, _ = run("curvelet_match", 0.7 * PRED, PRED, mu_rel=1e8)
    assert np.abs(m - PRED).max() < 1e-5 * np.abs(PRED).max()   # model unchanged


# ================================================================ curvelet_separation
@pytest.fixture(scope="module")
def directional():
    """Primary errors of every method on the directional case (computed once)."""
    out = {}
    for label, name, kw in (
            ("l2_local", "l2_local", {"filter_len": 0.02, "win_t": 0.4, "win_x": 32}),
            ("l2_global", "l2_global", {"filter_len": 0.04}),
            ("wavelet", "wavelet_unary_wiener", {}),
            ("threshold", "curvelet_separation", {}),
            ("hard", "curvelet_separation", {"threshold": "hard", "lambda1": 1.5}),
            ("bayesian", "curvelet_separation", {"mode": "bayesian"}),
            ("match", "curvelet_match", {"mu_rel": 0.0}),
            ("match_default", "curvelet_match", {}),
            ("wavelet_unregularised", "wavelet_unary_wiener", {"mu_rel": 0.0, "min_dof_ratio": None})):
        _, pe, d = run(name, DATA, PRED, **kw)
        out[label] = (rel(pe, PRIM), d)
    print("directional case, primary error: " +
          ", ".join(f"{k} {v[0]:.3f}" for k, v in out.items()))
    return out


def test_curvelet_beats_1d_steps_on_crossing_dips(directional):
    """Correction capability on a prediction wrong by dip. Measured: l2_local 0.719,
    l2_global 0.803, wavelet unregularised 0.467; curvelet hard (lambda 1.5, default)
    0.171, bayesian 0.268, curvelet_match unregularised 0.231. The regularised defaults
    (mu_rel 1: safe with a correct model) give up much of it here: curvelet_match 0.511,
    wavelet 0.816 - the do-no-harm vs correction trade-off (DESIGN.md)."""
    e = {k: v[0] for k, v in directional.items()}
    best_1d = min(e["l2_local"], e["l2_global"], e["wavelet_unregularised"])
    for k in ("threshold", "hard", "bayesian", "match"):
        assert e[k] < 0.65 * best_1d, (k, e[k], best_1d)
    assert e["threshold"] < 0.22 and e["hard"] < 0.22 and e["bayesian"] < 0.32
    assert e["match_default"] > e["match"]                     # the price of the regularisation


def test_bayesian_objective_monotone_and_convergence_report(directional):
    d = directional["bayesian"][1]
    obj = d["objective"]
    assert len(obj) == 21                                     # initial + 20 iterations (cap)
    assert np.all(np.diff(obj) <= 1e-9 * obj[0])              # monotone FISTA
    assert obj[-1] < 0.5 * obj[0]
    assert d["iterations_max"] == 20 and not d["converged_all"]
    _, _, d2 = run("curvelet_separation", DATA, PRED, mode="bayesian", iters=50, tol=0.05)
    assert d2["converged_all"] and d2["iterations_max"] < 50


def test_fista_is_faster_than_plain_ista():
    """Same objective, same step, one 32 x 256 patch: FISTA after 10 iterations at least
    matches plain ISTA after 20 (whole 64 x 512 gather: FISTA 20 iterations 60.5,
    ISTA 50 iterations 61.5)."""
    D, M = DATA[:32, 100:356], PRED[:32, 100:356]
    p = build_params("curvelet_separation", {"mode": "bayesian", "iters": 10, "tol": 0.0,
                                             "patch": [32, 256], "lambda1": 0.1, "lambda2": 0.1})
    fr = cv.frame(D.shape, p.nscales, p.nangles, True)
    sel = cv.selected(fr, p)
    _, _, hf, _ = cv.bayesian(fr, D, M, sel, p)
    Dp, Mp = fr.pad(D), fr.pad(M)
    A, At = (lambda c: fr.synthesis(c, crop=False)), fr.analysis_padded
    cD, cM = At(Dp), At(Mp)
    floor = p.eps * np.abs(cD).max()
    w1, w2 = np.maximum(np.abs(cM), floor), np.maximum(np.abs(cD - cM), floor)
    lam = cv._per_wedge(0.1, fr)
    x1, x2, L = cD - cM, cM.copy(), 4.0
    for _ in range(20):
        g = 2 * At(A(x1 + x2) - Dp)
        x1, x2 = cv.shrink(x1 - g / L, lam * w1 / L), cv.shrink(x2 - g / L, lam * w2 / L)
    ista20 = cv.objective(fr, x1, x2, Dp, Mp, w1, w2, lam, lam, 0.0)
    print(f"objective: FISTA 10 iterations {hf[-1]:.2f}, ISTA 20 iterations {ista20:.2f}")
    assert hf[-1] <= ista20


def test_scale_only_error_case_is_bounded():
    """When the prediction error is one global scale (1.1x), a convolution corrects it
    exactly and l2 is the right tool. Measured on hyperbolic events (48 x 400):
    threshold 0.076, bayesian 0.060, curvelet_match 0.027, l2_local 0.056."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_adapt_chain import CTX as C2, MULT as M2, PRIM as P2
    D = (P2 + M2).astype(np.float32)
    M = (1.1 * M2).astype(np.float32)
    for name, kw, lim in (("curvelet_separation", {}, 0.1), ("curvelet_match", {}, 0.05)):
        _, pe, _ = run_step(name, D, M, C2, build_params(name, kw))
        assert rel(pe, P2) < lim, (name, rel(pe, P2))


def test_validation():
    E = cfgmod.ConfigError
    bad = [({"threshold": "hard", "lambda1": 1.0}, "lambda1 > 1"), ({"threshold": "debiased", "lambda1": 0.8}, "lambda1 > 1"),
           ({"mode": "bayes"}, "mode"), ({"method": "bayes"}, "unknown key"), ({"eta": 1.0}, "unknown key"),
           ({"lambda1": [1.0, 1.0]}, "one value per scale"), ({"angles": [30, 10]}, "angles"),
           ({"scales": [7]}, "scales")]
    for params, msg in bad:
        with pytest.raises(E, match=msg):
            cfgmod.from_dict({"adapt": {"chain": [{"step": "curvelet_separation", "params": params}]}})
    with pytest.raises(E, match="needs complex"):
        cfgmod.from_dict({"adapt": {"chain": [{"step": "curvelet_match",
                                               "params": {"complex": False}}]}})
    cfgmod.from_dict({"adapt": {"chain": [{"step": "curvelet_match",
                                           "params": {"complex": False, "gain": "real"}}]}})
