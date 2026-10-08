"""Adaptive matching filters (L2 or L1) in sliding time-offset windows.

For each window W (a block of traces x samples of one gather) a single
non-causal filter f[l], l = -L..L, shared by all traces of the window, solves

    L2:  min_f  sum_{x,t in W} w^2 r^2 + lambda ||f||^2,    r = d - f * m
    L1:  min_f  sum_{x,t in W} w^2 sqrt(r^2 + eps^2) + lambda ||f||^2   (hybrid L1/L2)

    lambda = damping * mean(diag(R_W)) + damping_floor * mean_W'(mean(diag(R_W'))),
    R_W = X^T W^2 X,

where d is the data (target), m the predicted multiples and w the raw (Hann)
window weight (``taper: none``: w = 1 on the window support, so that one window
covering the gather equals the global filter).

Ridge toward identity (``mu_rel`` > 0): the objective gets mu ||f - delta||^2 with
delta the identity filter on the first regressor (lag 0 = 1, all else 0) and
mu = mu_rel * sum_W w^2 d^2 (the window's data energy). Where the regressors are weak
compared with the data, the filter stays near identity (the incoming model passes
unchanged) instead of being amplified to fit primaries; mu_rel = 0 is plain LS.

The floor term (relative to the gather-average prediction energy) stops the
filter from amplifying windows where the prediction is weak but the data are
not (e.g. primaries above the first multiple): with purely relative damping the
filter is scale invariant and would fit primaries with numerical tails of the
prediction.

L1 is solved by iteratively reweighted least squares (Guitton & Verschuur
2004), starting from the L2 filter: residual weights v = 1/sqrt(r^2 + eps^2),
eps = l1_eps * rms(w d) in the window, normalised to a weighted mean of 1 so
that lambda keeps the scale of the L2 system. Large residuals (strong primaries
that the prediction cannot explain) get small weights, so they pull the filter
much less than in L2: this is the standard remedy for primary leakage when
primaries are strong and localised relative to the multiples.

The matched prediction is blended with the partition-of-unity tapers, so
identity filters reproduce m exactly:

    matched = sum_W taper_W * (f_W * m),       demult = d - matched.

Sharing one short filter across many traces and samples is what keeps primary
leakage low: the filter has 2L+1 degrees of freedom against
(traces x samples) equations per window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import patches as win


@dataclass
class Params:
    half_len: int = 7            # L, filter has 2L+1 taps
    win_t: int = 125             # samples
    win_x: int = 16              # traces
    overlap_t: float = 0.5
    overlap_x: float = 0.5
    damping: float = 1e-3
    damping_floor: float = 1e-3
    norm: str = "l2"             # l2 | l1 (IRLS, hybrid L1/L2)
    l1_iters: int = 10
    l1_eps: float = 0.03         # hybrid threshold, relative to rms(w d) in the window
    max_gain: float | None = None          # see gain_mode
    max_energy_ratio: float | None = None  # rms(matched) <= ratio * rms(data)
    # total: rms(sum of all filtered regressors) <= max_gain * rms(first regressor);
    # each: rms(f_i * m_i) <= max_gain * rms(m_i) for every regressor separately
    gain_mode: str = "total"
    extra_damping: float = 1.0             # damping multiplier for regressors after the first
    taper: str = "hann"                    # estimation weights: hann (raw window bump) | none
    mu_rel: float = 0.0                    # ridge toward identity, relative to window data energy


def lagged(m: np.ndarray, L: int) -> np.ndarray:
    """Sliding view X[x, t, k] = m(x, t + k - L), k = 0..2L, i.e. lag l = L - k
    (zero-padded traces). Use :func:`to_lags` to turn solutions into lag order."""
    mp = np.pad(m, ((0, 0), (L, L)))
    return sliding_window_view(mp, 2 * L + 1, axis=1)


def to_lags(coef: np.ndarray) -> np.ndarray:
    """Coefficients over k (sliding-view order) -> filter over lags -L..L."""
    return coef[..., ::-1]


def estimate(d: np.ndarray, m: np.ndarray, L: int, weight: np.ndarray | None = None,
             damping: float = 1e-3) -> np.ndarray | None:
    """LS filter (lags -L..L) matching m to d over the whole arrays [ntr, nt].
    Returns None when the prediction has no energy."""
    X = lagged(np.asarray(m, np.float64), L)                     # [ntr, nt, 2L+1]
    d = np.asarray(d, np.float64)
    if weight is not None:
        w2 = np.asarray(weight, np.float64) ** 2
        R = np.einsum("xtk,xt,xtj->kj", X, w2, X)
        c = np.einsum("xtk,xt,xt->k", X, w2, d)
    else:
        R = np.einsum("xtk,xtj->kj", X, X)
        c = np.einsum("xtk,xt->k", X, d)
    diag = np.mean(np.diag(R))
    if diag <= 0:
        return None
    coef = np.linalg.solve(R + damping * diag * np.eye(len(R)), c)
    return to_lags(coef)


def apply(m: np.ndarray, f_lags: np.ndarray) -> np.ndarray:
    """y(x, t) = sum_l f[l] m(x, t - l)."""
    L = (len(f_lags) - 1) // 2
    return np.einsum("xtk,k->xt", lagged(np.asarray(m, np.float64), L), f_lags[::-1])


def _windows(shape, p: Params, wt, wx):
    ntr, nt = shape
    return (wt or win.make(nt, p.win_t, p.overlap_t), wx or win.make(ntr, p.win_x, p.overlap_x))


def _as_list(m):
    """Regressors as a list of [ntr, nt] arrays; True if a single array was given."""
    if isinstance(m, np.ndarray) and m.ndim == 2:
        return [m], True
    return list(m), False


def _lagged_window(mps, L, xa, xb, ta, tb):
    """X[x, t, r*(2L+1) + k] for all regressors r (one block of 2L+1 columns each)."""
    Xs = [sliding_window_view(mp[xa:xb, ta:tb + 2 * L], 2 * L + 1, axis=1) for mp in mps]
    return Xs[0] if len(Xs) == 1 else np.concatenate(Xs, axis=2)


def _cap(X, w2, dw, coef, L, p: Params, stats: dict | None):
    """Scale a window's filter down if it violates max_gain / max_energy_ratio."""
    if p.max_gain is None and p.max_energy_ratio is None:
        return coef
    nk = 2 * L + 1
    if p.max_gain is not None and p.gain_mode == "each":
        coef = coef.copy()
        for i in range(len(coef) // nk):
            blk = slice(i * nk, (i + 1) * nk)
            yi = np.einsum("xtk,k->xt", X[:, :, blk], coef[blk])
            ei = np.sqrt(np.sum(w2 * yi * yi))
            emi = np.sqrt(np.sum(w2 * X[:, :, i * nk + L] ** 2))   # regressor i, lag 0
            if emi > 0 and ei > p.max_gain * emi:
                coef[blk] *= p.max_gain * emi / ei
                if stats is not None:
                    stats["capped_gain"] = stats.get("capped_gain", 0) + 1
    y = np.einsum("xtk,k->xt", X, coef)
    ey = np.sqrt(np.sum(w2 * y * y))
    scale = 1.0
    if p.max_gain is not None and p.gain_mode == "total":
        em = np.sqrt(np.sum(w2 * X[:, :, L] ** 2))           # first regressor, lag 0
        if em > 0 and ey > p.max_gain * em:
            scale = min(scale, p.max_gain * em / ey)
            if stats is not None:
                stats["capped_gain"] = stats.get("capped_gain", 0) + 1
    if p.max_energy_ratio is not None:
        ed = np.sqrt(np.sum(w2 * dw * dw))
        if ey > p.max_energy_ratio * ed:
            scale = min(scale, p.max_energy_ratio * ed / ey if ey > 0 else 1.0)
            if stats is not None:
                stats["capped_energy"] = stats.get("capped_energy", 0) + 1
    return coef * scale


def estimate_filters(d: np.ndarray, m, p: Params,
                     wt: win.Windows | None = None, wx: win.Windows | None = None,
                     stats: dict | None = None) -> np.ndarray:
    """One filter per window and regressor, fitted jointly. ``m`` is one prediction
    [ntr, nt] (returns [nwx, nwt, 2L+1]) or a list of regressors (returns
    [nwx, nwt, nreg, 2L+1]); lag order -L..L, zeros where the regressors vanish."""
    ms, single = _as_list(m)
    wt, wx = _windows(d.shape, p, wt, wx)
    L = p.half_len
    nk = 2 * L + 1
    filt = np.zeros((len(wx), len(wt), len(ms), nk))
    mps = [np.pad(np.asarray(mi, np.float64), ((0, 0), (L, L))) for mi in ms]
    d = np.asarray(d, np.float64)
    # damping per coefficient: regressors after the first get extra_damping x lambda
    eye = np.diag(np.concatenate([np.full(nk, 1.0)] +
                                 [np.full(nk, p.extra_damping)] * (len(ms) - 1)))
    systems = []
    for ix in range(len(wx)):
        xa, xb = wx.starts[ix], wx.stops[ix]
        for it in range(len(wt)):
            ta, tb = wt.starts[it], wt.stops[it]
            # regressors extended by L on both sides with their true neighbours
            X = _lagged_window(mps, L, xa, xb, ta, tb)
            w2 = _weights2(wx, wt, ix, it, p)
            dw = d[xa:xb, ta:tb]
            R = np.einsum("xtk,xt,xtj->kj", X, w2, X)
            c = np.einsum("xtk,xt,xt->k", X, w2, dw)
            systems.append((ix, it, X, w2, dw, R, c, np.mean(np.diag(R))))
    live = [s[7] for s in systems if s[7] > 0]
    ref = float(np.mean(live)) if live else 0.0
    delta = np.zeros(len(eye))
    delta[L] = 1.0                               # identity filter on the first regressor
    for ix, it, X, w2, dw, R, c, dg in systems:
        if dg <= 0:
            continue
        lam = p.damping * dg + p.damping_floor * ref
        mu = p.mu_rel * float(np.sum(w2 * dw * dw))
        A = lam * eye + mu * np.eye(len(eye))
        coef = np.linalg.solve(R + A, c + mu * delta)
        if p.norm == "l1":
            coef = _irls_l1(X, w2, dw, coef, A, p, mu * delta)
        coef = _cap(X, w2, dw, coef, L, p, stats)
        if stats is not None:
            stats["windows"] = stats.get("windows", 0) + 1
        filt[ix, it] = to_lags(coef.reshape(len(ms), nk))
    return filt[:, :, 0] if single else filt


def _weights2(wx, wt, ix, it, p: Params) -> np.ndarray:
    """Squared estimation weights of window (ix, it) on its support."""
    xa, xb, ta, tb = wx.starts[ix], wx.stops[ix], wt.starts[it], wt.stops[it]
    if p.taper == "none":
        return np.ones((xb - xa, tb - ta))
    return (wx.raw[ix, xa:xb, None] * wt.raw[it, None, ta:tb]) ** 2


def _irls_l1(X, w2, dw, coef, damp, p: Params, prior=0.0):
    """Hybrid-L1 refinement of one window's filter (see module docstring)."""
    eps = p.l1_eps * np.sqrt(np.sum(w2 * dw**2) / max(np.sum(w2), 1e-300))
    if eps <= 0:
        return coef
    sw = np.sum(w2)
    for _ in range(p.l1_iters):
        r = dw - np.einsum("xtk,k->xt", X, coef)
        v = 1.0 / np.sqrt(r**2 + eps**2)
        v *= sw / np.sum(w2 * v)                 # weighted mean 1: lambda keeps its scale
        wv = w2 * v
        R = np.einsum("xtk,xt,xtj->kj", X, wv, X)
        c = np.einsum("xtk,xt,xt->k", X, wv, dw)
        coef = np.linalg.solve(R + damp, c + prior)
    return coef


def blend(m, filt: np.ndarray, p: Params,
          wt: win.Windows | None = None, wx: win.Windows | None = None) -> np.ndarray:
    """matched = sum_W taper_W * sum_r (f_{W,r} * m_r) with partition-of-unity tapers."""
    ms, single = _as_list(m)
    if single:
        filt = filt[:, :, None, :]
    wt, wx = _windows(ms[0].shape, p, wt, wx)
    L = (filt.shape[-1] - 1) // 2
    mps = [np.pad(np.asarray(mi, np.float64), ((0, 0), (L, L))) for mi in ms]
    out = np.zeros(ms[0].shape)
    for ix in range(len(wx)):
        xa, xb = wx.starts[ix], wx.stops[ix]
        for it in range(len(wt)):
            ta, tb = wt.starts[it], wt.stops[it]
            X = _lagged_window(mps, L, xa, xb, ta, tb)
            coef = filt[ix, it, :, ::-1].reshape(-1)
            y = np.einsum("xtk,k->xt", X, coef)
            out[xa:xb, ta:tb] += wx.norm[ix, xa:xb, None] * wt.norm[it, None, ta:tb] * y
    return out


def match_gather(d: np.ndarray, m, p: Params,
                 wt: win.Windows | None = None, wx: win.Windows | None = None,
                 stats: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive matching of one gather: ``m`` one prediction [ntr, nt] or a list of
    regressors (fitted jointly). Returns (matched [ntr, nt], filters)."""
    ms, _ = _as_list(m)
    wt, wx = _windows(d.shape, p, wt, wx)
    filt = estimate_filters(d, m, p, wt, wx, stats)
    return blend(m, filt, p, wt, wx), filt


def window_gains(m, filt: np.ndarray, p: Params,
                 wt: win.Windows | None = None, wx: win.Windows | None = None) -> np.ndarray:
    """Per-window gain [nwx, nwt] = rms_w(sum_r f_r * m_r) / rms_w(m_0), weighted by
    the raw window bumps (0 where the first regressor has no energy)."""
    ms, single = _as_list(m)
    if single:
        filt = filt[:, :, None, :]
    wt, wx = _windows(ms[0].shape, p, wt, wx)
    L = (filt.shape[-1] - 1) // 2
    mps = [np.pad(np.asarray(mi, np.float64), ((0, 0), (L, L))) for mi in ms]
    g = np.zeros((len(wx), len(wt)))
    for ix in range(len(wx)):
        xa, xb = wx.starts[ix], wx.stops[ix]
        for it in range(len(wt)):
            ta, tb = wt.starts[it], wt.stops[it]
            X = _lagged_window(mps, L, xa, xb, ta, tb)
            w2 = _weights2(wx, wt, ix, it, p)
            y = np.einsum("xtk,k->xt", X, filt[ix, it, :, ::-1].reshape(-1))
            em = np.sum(w2 * X[:, :, L] ** 2)
            g[ix, it] = np.sqrt(np.sum(w2 * y * y) / em) if em > 0 else 0.0
    return g
