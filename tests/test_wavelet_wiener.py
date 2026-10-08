"""wavelet_unary_wiener: the log-Gabor tight frame (docs/THEORY.md 11.1, 11.4) and
the complex unary Wiener filter (11.2, 11.3, 11.6) on synthetics with known answers."""

import numpy as np
import pytest

from srme.adapt.steps import Ctx, build_params, run_step
from srme.adapt.transforms import LogGaborFrame
from srme.wavelet import ricker

DT = 0.004
NT = 500
OFF = 25.0 * np.arange(48)
CTX = Ctx(DT, 0.0, OFF, -OFF, 0 * OFF)


def events(offsets, nt, evs, f0=20.0):
    t = DT * np.arange(nt)
    out = np.zeros((len(offsets), nt))
    for t0, v, a in evs:
        tx = np.sqrt(t0 ** 2 + (offsets / v) ** 2)
        for i, ti in enumerate(tx):
            out[i] += a * ricker(t - ti, f0)
    return out


MULT = events(OFF, NT, [(0.7, 1500, 1.0), (1.1, 1500, -0.7), (1.5, 1500, 0.5)])


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a, float) - b) / np.linalg.norm(b))


def W(**kw):
    return build_params("wavelet_unary_wiener", kw)


def run(D, M, **kw):
    """The unregularised estimator of THEORY 11.2 (mu_rel 0, windows from n_periods)
    unless overridden; the regularised defaults are tested separately."""
    kw = {"mu_rel": 0.0, "min_dof_ratio": None, **kw}
    return run_step("wavelet_unary_wiener", np.asarray(D, np.float32), np.asarray(M, np.float32),
                    CTX, W(**kw))


def apply_response(x, H):
    """Real trace filtered by H(f) on f >= 0 (complex: Hermitian extension)."""
    n = 2 * NT
    return np.fft.irfft(np.fft.rfft(x, n) * H, n)[:, :NT]


# ================================================================ transform
@pytest.fixture(scope="module")
def frame():
    return LogGaborFrame(NT, DT)


def test_frame_partition_and_layout(frame):
    assert np.abs((frame.psi ** 2).sum(0) - 1).max() < 1e-12
    assert frame.nbands == 18 + 2                       # 3-60 Hz, 4 voices, + L, H
    c = frame.centres[1:-1]
    assert c[-1] == pytest.approx(60.0) and c[0] == pytest.approx(60.0 * 2 ** (-17 / 4))
    assert np.allclose(np.diff(np.log2(c)), 0.25)
    assert frame.q_ripple < 1e-3                        # 0.02 % with sigma = 1/V
    assert np.all(frame.psi[1:, 0] == 0)                # DC only in the low-pass residual


def test_frame_perfect_reconstruction_and_parseval(rng, frame):
    x = rng.standard_normal((5, NT))
    bl = MULT[:5]
    for sig in (x, bl):
        Wc = frame.analysis(sig)
        assert rel(frame.synthesis(Wc), sig) < 1e-6
        assert np.sum(np.abs(Wc) ** 2) == pytest.approx(np.sum(sig ** 2), rel=1e-10)


def test_frame_adjoint_dot_product(rng, frame):
    x = rng.standard_normal((3, NT))
    V = rng.standard_normal((frame.nbands, 3, frame.nfft)) + 1j * rng.standard_normal((frame.nbands, 3, frame.nfft))
    lhs = np.real(np.vdot(frame.analysis(x), V))
    assert lhs == pytest.approx(np.sum(x * frame.synthesis(V)), rel=1e-10)


def test_frame_trace_ends_no_wraparound(frame):
    """Spikes at the first and last samples: exact reconstruction, and band-scale
    coefficients inside the record equal those of a 60-sigma padded frame (no
    wrap-around). The residual bands have 1/t tails (analytic jump at DC /
    Nyquist): not adapted by default."""
    ref = LogGaborFrame(NT, DT, pad_sigmas=60.0)
    for pos in (0, NT - 1):
        sp = np.zeros((1, NT))
        sp[0, pos] = 1.0
        assert np.abs(frame.synthesis(frame.analysis(sp)) - sp).max() < 1e-12
        a, b = frame.analysis(sp)[..., :NT], ref.analysis(sp)[..., :NT]
        e = np.sqrt((np.abs(a - b) ** 2).sum(-1) / (np.abs(b) ** 2).sum(-1))[:, 0]
        assert e[1:-1].max() < 1e-5, e[1:-1].max()


# ================================================================ unary Wiener
def test_a_constant_scale_full_removal():
    m, pe, d = run(0.7 * MULT, MULT, mu_rel=0.0, adapt_residuals=True)
    live = d["energy_model"] > 1e-6 * d["energy_model"].max()
    assert np.allclose(d["gain_p50"][live], 0.7, atol=1e-6)
    assert np.allclose(d["phase_p50"][live], 0.0, atol=1e-4)
    assert np.linalg.norm(pe) < 1e-5 * np.linalg.norm(0.7 * MULT)


def test_b_frequency_dependent_gain_and_phase_rotation():
    """True multiples = prediction x A(f) e^{i 30 deg} (A: 0.6 -> 1.4 over 0-60 Hz).
    Per scale: |a| = the band's energy-weighted A, arg a = 30 deg; a short real L2
    filter (20 ms) cannot represent the rotation and does much worse."""
    f = np.fft.rfftfreq(2 * NT, DT)
    A = 0.6 + 0.8 * np.clip(f / 60.0, 0, 1)
    H = A * np.exp(1j * np.deg2rad(30.0))
    H[0] = A[0]
    Dm = apply_response(MULT, H)
    m, pe, d = run(Dm, MULT)
    fr = LogGaborFrame(NT, DT)
    S = np.abs(np.fft.rfft(MULT, fr.nfft, axis=-1)) ** 2
    Ff = np.arange(fr.nf) / (fr.nfft * DT)
    Aw = 0.6 + 0.8 * np.clip(Ff / 60.0, 0, 1)
    for k in range(1, fr.nbands - 1):
        wk = (fr.psi[k] ** 2 * S).sum(0)
        expected = float((wk * Aw).sum() / wk.sum())
        assert d["gain_p50"][k] == pytest.approx(expected, rel=0.02), (fr.centres[k], expected)
        assert d["phase_p50"][k] == pytest.approx(30.0, abs=0.5)
    res = rel(m, Dm)
    m2, _, _ = run_step("l2_local", Dm.astype(np.float32), MULT.astype(np.float32), CTX,
                        build_params("l2_local", {"filter_len": 0.02, "win_t": 0.5, "win_x": 16}))
    res_l2 = rel(m2, Dm)
    print(f"(b) residual: unary Wiener {res:.4f}, 20 ms L2 {res_l2:.4f}")
    assert res < 0.015                                # measured 0.008
    assert res < 0.3 * res_l2                         # measured 0.053


@pytest.fixture(scope="module")
def random_primaries():
    rng = np.random.default_rng(7)
    w = ricker(DT * (np.arange(61) - 30), 25.0)
    r = rng.standard_normal((48, NT)) * (rng.random((48, NT)) < 0.05)
    P = np.stack([np.convolve(ri, w, mode="same") for ri in r])
    return P * 0.5 * np.linalg.norm(MULT) / np.linalg.norm(P)


def test_c_uncorrelated_primary_leakage(random_primaries):
    """Random-reflectivity primaries (half the multiple energy) overlapping the
    multiples, uncorrelated with the prediction. Measured leakage rms(P_est - P)/rms(P):
    0.175 with the default windows (3 periods x 9 traces), 0.131 with 5 x 15, 0.242
    with 2 x 5 (l2_local 16 traces x 0.5 s: 0.130). Larger windows, less leakage."""
    P = random_primaries
    D = P + MULT
    leak = {}
    for name, kw in (("small", {"n_periods": 2, "n_traces": 5}), ("default", {}),
                     ("large", {"n_periods": 5, "n_traces": 15})):
        _, pe, _ = run(D, MULT, **kw)
        leak[name] = rel(pe, P)
    print(f"(c) primary leakage: {leak}")
    assert leak["default"] < 0.2
    assert leak["large"] < 0.15
    assert leak["large"] < leak["default"] < leak["small"]


def test_d_regularisation_limits():
    """a = (<D,M> + mu) / (<M,M> + mu), mu = mu_rel <|D|^2>. With D = 0.7 M:
    a = (0.7 + 0.49 mu_rel) / (1 + 0.49 mu_rel) exactly; mu -> 0 gives the LS gain 0.7,
    mu -> inf gives a = 1 (model unchanged), and mu stops a weak model being amplified."""
    D = 0.7 * MULT
    _, _, d0 = run(D, MULT, mu_rel=0.0)
    live = np.isfinite(d0["gain_p50"]) & (d0["energy_model"] > 1e-6 * d0["energy_model"].max())
    assert np.allclose(d0["gain_p50"][live], 0.7, atol=1e-6)
    for r in (1.0, 10.0):
        _, _, d = run(D, MULT, mu_rel=r)
        assert np.allclose(d["gain_p50"][live], (0.7 + 0.49 * r) / (1 + 0.49 * r), rtol=1e-5)
    m, _, _ = run(D, MULT, mu_rel=1e8, adapt_residuals=True)
    assert np.abs(m - MULT).max() < 1e-5 * np.abs(MULT).max()   # model unchanged
    weak = 1e-3 * MULT
    _, _, dn = run(D, weak, mu_rel=0.0)
    _, _, dm = run(D, weak, mu_rel=0.1)
    assert np.nanmax(dn["gain_p95"]) > 100 and np.nanmax(dm["gain_p95"]) < 1.1


def test_options_clip_phase_disable_smooth():
    f = np.fft.rfftfreq(2 * NT, DT)
    H = 1.8 * np.exp(1j * np.deg2rad(40.0)) * np.ones_like(f)
    H[0] = 1.8
    Dm = apply_response(MULT, H)
    _, _, d = run(Dm, MULT, gain_clip=[0.5, 1.5], max_phase=20.0)
    live = d["adapted"] & np.isfinite(d["gain_p50"])
    assert np.nanmax(d["gain_p95"][live]) <= 1.5 + 1e-6
    assert np.nanmax(np.abs(d["phase_p95"][live])) <= 20.0 + 1e-6
    assert np.nanmax(d["clipped_frac"]) > 0.5
    # a disabled scale passes the model unchanged (a = 1)
    m, _, dd = run(Dm, MULT, disable_hz=[15.0])
    k = int(np.argmin(np.abs(dd["band_centres_hz"] - 15.0)))
    assert not dd["adapted"][k] and np.isnan(dd["gain_p50"][k])
    with pytest.raises(ValueError, match="half a voice"):
        run(Dm, MULT, disable_hz=[100.0])                 # outside the band
    # extra smoothing: a varies less from sample to sample
    rng = np.random.default_rng(3)
    noisy = Dm + 0.3 * np.std(Dm) * rng.standard_normal(Dm.shape)
    _, _, d1 = run(noisy, MULT, diag_full=True)
    _, _, d2 = run(noisy, MULT, diag_full=True, smooth=[3, 3])
    tv = lambda a: np.abs(np.diff(a[10], axis=-1)).mean()
    assert tv(d2["a_full"]) < 0.7 * tv(d1["a_full"])


def test_max_lag_recovers_a_time_shift():
    """Data = prediction delayed by 12 ms: without the lag search a unary phase
    cannot follow the delay at high frequencies; with max_lag 16 ms it is found."""
    Ds = np.roll(MULT, 3, axis=1)
    m0, _, _ = run(Ds, MULT)
    m1, _, d1 = run(Ds, MULT, max_lag=0.016)
    print(f"lag: residual {rel(m0, Ds):.4f} without, {rel(m1, Ds):.4f} with the lag search")
    assert rel(m1, Ds) < 0.01 and rel(m1, Ds) < 0.2 * rel(m0, Ds)
    live = np.isfinite(d1["lag_mean"]) & (d1["energy_model"] > 1e-3 * d1["energy_model"].max())
    assert np.allclose(d1["lag_mean"][live], 0.012, atol=1e-3)
    assert "lag_s_b05" in d1
    # max_lag 0 reproduces the plain unary filter exactly
    a, _, _ = run(Ds, MULT, max_lag=0.0)
    assert np.array_equal(a, m0)


def test_config_validation():
    from srme import config as cfgmod
    for bad, msg in (({"sigma": 0.1}, "sigma"), ({"max_lag": -1.0}, "max_lag"),
                     ({"fmin": 70.0}, "fmin"), ({"gain_clip": [2.0, 1.0]}, "gain_clip")):
        with pytest.raises(cfgmod.ConfigError, match=msg):
            cfgmod.from_dict({"adapt": {"chain": [{"step": "wavelet_unary_wiener", "params": bad}]}})
    with pytest.raises(ValueError, match="Nyquist"):
        run(MULT, MULT, fmax=130.0)


def test_default_regularisation_does_no_harm_with_true_model(random_primaries):
    """Defaults (mu_rel 1, min_dof_ratio 30) with the true multiples as model: the
    primaries are almost untouched, unlike the unregularised estimator."""
    P = random_primaries
    _, pe0, _ = run(P + MULT, MULT)                                   # unregularised
    _, pe1, d1 = run_step("wavelet_unary_wiener", (P + MULT).astype(np.float32),
                          MULT.astype(np.float32), CTX, W())
    print(f"true model, primary error: unregularised {rel(pe0, P):.3f}, defaults {rel(pe1, P):.3f}")
    assert rel(pe1, P) < 0.5 * rel(pe0, P)
    assert np.all(d1["dof_ratio"][d1["adapted"]] >= 30 * 0.95) or d1["dof_capped"].any()
