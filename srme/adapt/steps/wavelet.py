"""``wavelet_unary_wiener``: complex unary Wiener matching in an analytic
log-Gabor wavelet frame (after Ventosa et al. 2012; equations and the
differences from the paper in docs/THEORY.md section 11).

Per band scale s, the data and model coefficients W^D_s, W^M_s (complex, one
trace at a time, :class:`srme.adapt.transforms.LogGaborFrame`) give one complex
coefficient per sample

    a_s(t, x) = (N_s + mu_s) / (E_s + mu_s),   N_s = <w W^D_s conj(W^M_s)>,  E_s = <w |W^M_s|^2>,
    mu_s = mu_rel <w |W^D_s|^2>   (pulls a toward 1 = model unchanged where the model is weak),

where <w .> is a sliding Hann-weighted average over n_periods / f_s in time and
n_traces traces (renormalised at the gather edges, restricted to the record), or
sized per scale by ``min_dof_ratio``. Options: max_gain and gain clip on |a|, phase limit, extra smoothing, disabled scales (a = 1),
adapted residual bands, and an integer-lag search (``max_lag``) blended with
smooth lag weights. matched = synthesis(a W^M); the residual bands are left
untouched unless ``adapt_residuals``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ...units import unit
from ..safeguards import WindowAverage as _Smoother
from ..safeguards import odd_length as _odd
from ..transforms import LogGaborFrame
from . import register


@dataclass
class Params:
    voices: int = unit(None, 4)      # voices per octave
    fmin: float = unit("Hz", 3.0)    # Hz, lowest band centre (approximately)
    fmax: float = unit("Hz", 60.0)   # Hz, highest band centre
    sigma: float | None = unit("octave", None)  # octaves, Gaussian width; None = 1 / voices
    pad_sigmas: float = unit(None, 6.0)  # end padding in time widths of the lowest scale
    n_periods: float = unit(None, 3.0)  # time window = n_periods / f_s (ignored with min_dof_ratio)
    n_traces: int = unit("traces", 9)  # trace window
    taper: str = "hann"              # averaging window: hann | box (uniform)
    # minimum ratio of independent samples in the window (band bandwidth x effective
    # window length x effective traces) to free parameters (1 complex gain): sets the
    # time window per scale; None = n_periods
    min_dof_ratio: float | None = unit(None, 30.0)
    mu_rel: float = unit(None, 1.0)  # regularisation toward a = 1, relative to the local data energy
    max_gain: float | None = unit(None, None)  # |a| <= max_gain (phase kept)
    gain_clip: list[float] | None = unit(None, None)  # [lo, hi] on |a|
    max_phase: float | None = unit("deg", None)  # degrees, |arg a| limit
    # [m_t, m_x]: extra average over m_t windows x m_x traces
    smooth: list[float] | None = unit((None, "traces"), None)
    # scales (nearest centre, within half a voice) left at a = 1
    disable_hz: list[float] | None = unit("Hz", None)
    adapt_residuals: bool = False    # also adapt the low- and high-pass residual bands
    max_lag: float = unit("s", 0.0)  # s, integer-lag search +-max_lag (0 = off)
    diag_full: bool = False          # store the complex a(s, t, x) field (small tests only)


def _check(p: Params) -> None:
    if p.voices < 1 or not 0 < p.fmin < p.fmax:
        raise ValueError("voices >= 1 and 0 < fmin < fmax required")
    if p.sigma is not None and p.sigma < 0.75 / p.voices:
        raise ValueError(f"sigma must be >= 0.75 / voices = {0.75 / p.voices:.3f} octaves "
                         f"(narrower Gaussians do not overlap: the frame windows lose their shape)")
    if p.pad_sigmas < 2 or p.n_periods <= 0 or p.n_traces < 1:
        raise ValueError("pad_sigmas >= 2, n_periods > 0 and n_traces >= 1 required")
    if p.mu_rel < 0:
        raise ValueError("mu_rel must be >= 0")
    if p.max_gain is not None and p.max_gain <= 0:
        raise ValueError("max_gain must be > 0")
    if p.taper not in ("hann", "box"):
        raise ValueError("taper must be hann|box")
    if p.min_dof_ratio is not None and p.min_dof_ratio <= 0:
        raise ValueError("min_dof_ratio must be > 0")
    if p.gain_clip is not None and (len(p.gain_clip) != 2 or not 0 <= p.gain_clip[0] < p.gain_clip[1]):
        raise ValueError("gain_clip must be [lo, hi] with 0 <= lo < hi")
    if p.max_phase is not None and not 0 <= p.max_phase <= 180:
        raise ValueError("max_phase must be in [0, 180] degrees")
    if p.smooth is not None and (len(p.smooth) != 2 or min(p.smooth) < 1):
        raise ValueError("smooth must be [m_t, m_x] >= 1")
    if p.max_lag < 0:
        raise ValueError("max_lag must be >= 0")


@lru_cache(maxsize=8)
def frame(nt: int, dt: float, fmin: float, fmax: float, voices: int, sigma, pad_sigmas: float):
    return LogGaborFrame(nt, dt, fmin, fmax, voices, sigma, pad_sigmas)


def _wpercentiles(v, w, qs=(5, 50, 95)):
    v, w = np.ravel(v), np.ravel(w)
    if w.sum() <= 0:
        return [np.nan] * len(qs)
    o = np.argsort(v)
    cw = np.cumsum(w[o]) / w.sum()
    return [float(v[o][min(np.searchsorted(cw, q / 100.0), len(v) - 1)]) for q in qs]


def _eff(n: int, taper: str) -> float:
    """Effective length (sum w)^2 / sum w^2 of a Hann (~2n/3) or box (n) window."""
    if taper == "box":
        return float(n)
    from ..safeguards import hann
    w = hann(n)
    return float(w.sum() ** 2 / np.sum(w * w))


def band_bandwidth(fr: LogGaborFrame, k: int) -> float:
    """Equivalent bandwidth (Hz) of band k: integral of Psi_k^2 over f >= 0."""
    return float(np.sum(fr.psi[k] ** 2) / (fr.nfft * fr.dt))


def dof_ratio(fr, k, p, nt_w, nx_w, dt, ntr, nt) -> float:
    """Independent complex samples per window / free parameters (1 complex gain):
    bandwidth x effective duration x effective traces (capped by the gather size)."""
    tw = min(_eff(nt_w, p.taper), nt) * dt
    xw = min(_eff(nx_w, p.taper), ntr)
    return band_bandwidth(fr, k) * tw * xw


def dof_window(fr, k, p, nx_w, dt) -> float:
    """Time window (samples) giving ``min_dof_ratio`` for band k with nx_w traces."""
    need_t = p.min_dof_ratio / (band_bandwidth(fr, k) * _eff(nx_w, p.taper))   # effective s
    ratio = _eff(101, p.taper) / 101                                            # eff / length
    return need_t / ratio / dt


@register("wavelet_unary_wiener", Params, check=_check)
def wavelet_unary_wiener(D, M, ctx, p: Params):
    """Complex unary Wiener matching per scale in an analytic log-Gabor wavelet frame
    (after Ventosa et al. 2012)."""
    ntr, nt = D.shape
    if p.fmax >= 0.5 / ctx.dt:
        raise ValueError(f"fmax {p.fmax} Hz must be below Nyquist {0.5 / ctx.dt:g} Hz")
    fr = frame(nt, ctx.dt, p.fmin, p.fmax, p.voices, p.sigma, p.pad_sigmas)
    WD, WM = fr.analysis(D), fr.analysis(M)              # [K, ntr, nfft]
    K = fr.nbands
    adapt = np.ones(K, bool)
    adapt[[0, K - 1]] = p.adapt_residuals
    for f in p.disable_hz or []:
        d = np.abs(np.log2(fr.centres[1:-1] / f)) * p.voices
        if d.min() > 0.5:
            raise ValueError(f"disable_hz: no scale centre within half a voice of {f} Hz")
        adapt[1 + int(np.argmin(d))] = False
    L = int(round(p.max_lag / ctx.dt))
    lags = sorted(range(-L, L + 1), key=lambda l: (abs(l), l))
    out = WM.copy()
    win_s, dof = np.full(K, np.nan), np.full(K, np.nan)
    diag: dict = {"band_centres_hz": fr.centres, "adapted": adapt, "q_ripple": fr.q_ripple}
    summ = {k: np.full(K, np.nan) for k in ("gain_p05", "gain_p50", "gain_p95", "phase_p05",
                                             "phase_p50", "phase_p95", "lag_mean")}
    summ["clipped_frac"] = np.zeros(K)
    summ["energy_model"] = np.sum(np.abs(WM[..., :nt]) ** 2, axis=(1, 2))
    a_full = np.ones((K, ntr, nt), np.complex64) if p.diag_full else None
    ext = lambda a: np.concatenate([a, np.repeat(a[:, -1:], fr.nfft - nt, axis=1)], axis=1)
    for k in range(K):
        if not adapt[k]:
            continue
        nx_w = _odd(p.n_traces, 1, 2 * ntr - 1)
        if p.min_dof_ratio is not None:
            nt_w = _odd(dof_window(fr, k, p, nx_w, ctx.dt), 3, 2 * nt - 1)
        else:
            nt_w = _odd(p.n_periods / fr.centres[k] / ctx.dt, 3, 2 * nt - 1)
        win_s[k], dof[k] = nt_w * ctx.dt, dof_ratio(fr, k, p, nt_w, nx_w, ctx.dt, ntr, nt)
        sm = _Smoother((ntr, nt), nt_w, nx_w, p.taper)
        sm2 = _Smoother((ntr, nt), _odd(nt_w * p.smooth[0], 3, 2 * nt - 1),
                        _odd(p.smooth[1], 1, 2 * ntr - 1)) if p.smooth else None
        wd = WD[k, :, :nt]
        Ed = np.maximum(sm(np.abs(wd) ** 2), 0.0) if p.mu_rel > 0 else 0.0
        a_l, score, shifted, clipped = [], [], [], 0.0
        for l in lags:
            wm = np.roll(WM[k], l, axis=-1) if l else WM[k]
            wr = wm[:, :nt]
            N = sm(wd * np.conj(wr))
            E = np.maximum(sm(np.abs(wr) ** 2), 0.0)
            mu = p.mu_rel * Ed
            den = E + mu
            live = den > 1e-30 * max(den.max(), 1e-300)
            # a = (<D, M> + mu) / (<M, M> + mu): mu pulls a toward 1 (model unchanged)
            a = np.where(live, (N + mu) / np.where(live, den, 1.0), 1.0 if p.mu_rel > 0 else 0.0)
            if p.max_gain is not None:
                g = np.abs(a)
                a = np.where(g > p.max_gain, a * p.max_gain / np.where(g > 0, g, 1.0), a)
            if p.gain_clip is not None:
                g = np.abs(a)
                gc = np.clip(g, *p.gain_clip)
                if l == 0:
                    clipped = float(np.mean(gc[live] != g[live])) if live.any() else 0.0
                a = np.where(g > 0, a * gc / np.where(g > 0, g, 1.0), 0.0)
            if p.max_phase is not None:
                ph = np.clip(np.angle(a), -np.deg2rad(p.max_phase), np.deg2rad(p.max_phase))
                a = np.abs(a) * np.exp(1j * ph)
            if sm2 is not None:
                a = sm2(a)
            a_l.append(a)
            score.append(np.abs(N) / np.sqrt(E + 1e-300))
            shifted.append(wm)
            if l == 0:
                E0 = E
        if len(lags) > 1:
            best = np.argmax(np.stack(score), axis=0)       # first max: smallest |lag|
            c = [sm((best == i).astype(float)) for i in range(len(lags))]
        else:
            c = [np.ones((ntr, nt))]
        a_eff = sum(ci * ai for ci, ai in zip(c, a_l))
        out[k] = sum(ext(ci * ai) * wi for ci, ai, wi in zip(c, a_l, shifted))
        lag_eff = sum(ci * l for ci, l in zip(c, lags)) * ctx.dt
        # diagnostics: decimated fields and energy-weighted summaries
        st, sx = max(1, nt_w // 2), max(1, (nx_w + 1) // 2)
        diag[f"gain_b{k:02d}"] = np.abs(a_eff[::sx, ::st]).astype(np.float32)
        diag[f"phase_deg_b{k:02d}"] = np.rad2deg(np.angle(a_eff[::sx, ::st])).astype(np.float32)
        if L:
            diag[f"lag_s_b{k:02d}"] = lag_eff[::sx, ::st].astype(np.float32)
            summ["lag_mean"][k] = float(np.sum(E0 * lag_eff) / max(E0.sum(), 1e-300))
        summ["gain_p05"][k], summ["gain_p50"][k], summ["gain_p95"][k] = _wpercentiles(np.abs(a_eff), E0)
        (summ["phase_p05"][k], summ["phase_p50"][k],
         summ["phase_p95"][k]) = _wpercentiles(np.rad2deg(np.angle(a_eff)), E0)
        summ["clipped_frac"][k] = clipped
        if a_full is not None:
            a_full[k] = a_eff
    if fr.q_ripple > 0.05:
        warnings.warn(f"wavelet frame ripple {fr.q_ripple:.1%}: increase sigma", stacklevel=2)
    matched = fr.synthesis(out)
    summ["energy_matched"] = np.sum(np.abs(out[..., :nt]) ** 2, axis=(1, 2))
    diag.update({k: v.astype(np.float32) for k, v in summ.items()})
    diag["window_s"] = win_s.astype(np.float32)
    diag["dof_ratio"] = dof.astype(np.float32)
    if p.min_dof_ratio is not None:          # target not reachable within the gather
        diag["dof_capped"] = adapt & (dof < 0.999 * p.min_dof_ratio)
    if a_full is not None:
        diag["a_full"] = a_full
    return matched, diag
