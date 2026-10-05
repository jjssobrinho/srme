"""Adaptive matching filters (L2 or L1) in sliding time-offset windows.

For each window W (a block of traces x samples of one gather) a single
non-causal filter f[l], l = -L..L, shared by all traces of the window, solves

    L2:  min_f  sum_{x,t in W} w^2 r^2 + lambda ||f||^2,    r = d - f * m
    L1:  min_f  sum_{x,t in W} w^2 sqrt(r^2 + eps^2) + lambda ||f||^2   (hybrid L1/L2)

    lambda = damping * mean(diag(R_W)) + damping_floor * mean_W'(mean(diag(R_W'))),
    R_W = X^T W^2 X,

where d is the data (target), m the predicted multiples and w the raw (Hann)
window weight.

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

from . import windows as win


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


def estimate_filters(d: np.ndarray, m: np.ndarray, p: Params,
                     wt: win.Windows | None = None, wx: win.Windows | None = None) -> np.ndarray:
    """One filter per window: [nwx, nwt, 2L+1] in lag order (zeros where m = 0)."""
    wt, wx = _windows(d.shape, p, wt, wx)
    L = p.half_len
    filt = np.zeros((len(wx), len(wt), 2 * L + 1))
    mp = np.pad(np.asarray(m, np.float64), ((0, 0), (L, L)))
    d = np.asarray(d, np.float64)
    eye = np.eye(2 * L + 1)
    systems = []
    for ix in range(len(wx)):
        xa, xb = wx.starts[ix], wx.stops[ix]
        for it in range(len(wt)):
            ta, tb = wt.starts[it], wt.stops[it]
            # prediction extended by L on both sides with its true neighbours
            X = sliding_window_view(mp[xa:xb, ta:tb + 2 * L], 2 * L + 1, axis=1)
            w2 = (wx.raw[ix, xa:xb, None] * wt.raw[it, None, ta:tb]) ** 2
            dw = d[xa:xb, ta:tb]
            R = np.einsum("xtk,xt,xtj->kj", X, w2, X)
            c = np.einsum("xtk,xt,xt->k", X, w2, dw)
            systems.append((ix, it, X, w2, dw, R, c, np.mean(np.diag(R))))
    live = [s[7] for s in systems if s[7] > 0]
    ref = float(np.mean(live)) if live else 0.0
    for ix, it, X, w2, dw, R, c, dg in systems:
        if dg <= 0:
            continue
        lam = p.damping * dg + p.damping_floor * ref
        coef = np.linalg.solve(R + lam * eye, c)
        if p.norm == "l1":
            coef = _irls_l1(X, w2, dw, coef, lam * eye, p)
        filt[ix, it] = to_lags(coef)
    return filt


def _irls_l1(X, w2, dw, coef, damp, p: Params):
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
        coef = np.linalg.solve(R + damp, c)
    return coef


def blend(m: np.ndarray, filt: np.ndarray, p: Params,
          wt: win.Windows | None = None, wx: win.Windows | None = None) -> np.ndarray:
    """matched = sum_W taper_W * (f_W * m) with partition-of-unity tapers."""
    wt, wx = _windows(m.shape, p, wt, wx)
    L = (filt.shape[-1] - 1) // 2
    mp = np.pad(np.asarray(m, np.float64), ((0, 0), (L, L)))
    out = np.zeros(m.shape)
    for ix in range(len(wx)):
        xa, xb = wx.starts[ix], wx.stops[ix]
        for it in range(len(wt)):
            ta, tb = wt.starts[it], wt.stops[it]
            X = sliding_window_view(mp[xa:xb, ta:tb + 2 * L], 2 * L + 1, axis=1)
            y = np.einsum("xtk,k->xt", X, filt[ix, it, ::-1])
            out[xa:xb, ta:tb] += wx.norm[ix, xa:xb, None] * wt.norm[it, None, ta:tb] * y
    return out


def match_gather(d: np.ndarray, m: np.ndarray, p: Params,
                 wt: win.Windows | None = None, wx: win.Windows | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive matching of one gather ``m`` [ntr, nt] to ``d``.
    Returns (matched [ntr, nt], filters [nwx, nwt, 2L+1])."""
    wt, wx = _windows(d.shape, p, wt, wx)
    filt = estimate_filters(d, m, p, wt, wx)
    return blend(m, filt, p, wt, wx), filt
