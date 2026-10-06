"""High-resolution parabolic Radon transform (frequency domain) for trace
interpolation/extrapolation in NMO-corrected gathers.

Model: d(h, t) = sum_q m(q, t - q (h / h_ref)^2), i.e. per frequency
    D(h, f) = sum_q L(f, h, q) M(q, f),  L = exp(-i 2 pi f q (h / h_ref)^2).

Inversion per frequency (damped, model-weighted least squares)
    M = W L^H (L W L^H + lambda I)^{-1} D,
the data-space form (nh x nh systems, nh < nq). W = diag(w) starts at 1 and is
updated by IRLS from the model energy summed over frequency,
w_q = E_q / max(E) + eps, which focuses energy (high resolution, Sacchi &
Ulrych 1995 style) and lets the low frequencies constrain the high ones.

Assumptions and limits (documented in docs/DESIGN.md):
* after NMO, events are approximately parabolic over the fitted offsets
  (true for flat/gently dipping reflectors in CMP gathers with a reasonable
  NMO velocity; residual hyperbolic curvature is absorbed by the q range);
* the near-offset gap is filled by extrapolation of smooth amplitude and
  moveout trends; apex-shifted events (diffractions, steep dips in shot
  gathers) and rapid AVO changes near zero offset are not represented;
* aliasing in q is avoided if dq <= 1 / (fmax (h_max / h_ref)^2).
"""

from __future__ import annotations

import numpy as np
from scipy import fft as sfft


def q_axis(q_min: float, q_max: float, fmax: float, nq: int | None = None,
           oversample: float = 2.0) -> np.ndarray:
    if nq is None:
        dq = 1.0 / (fmax * oversample)
        nq = int(np.ceil((q_max - q_min) / dq)) + 1
    return np.linspace(q_min, q_max, nq)


def operator(freqs: np.ndarray, offsets: np.ndarray, q: np.ndarray, h_ref: float) -> np.ndarray:
    """L[f, h, q] (complex128)."""
    x2 = (np.asarray(offsets, float) / h_ref) ** 2
    return np.exp(-2j * np.pi * freqs[:, None, None] * x2[None, :, None] * q[None, None, :])


def invert(D: np.ndarray, L: np.ndarray, damping: float = 1e-2, iters: int = 3,
           eps: float = 1e-3) -> np.ndarray:
    """Model M[f, q] from D[f, h] and L[f, h, q]."""
    nf, nh, nq = L.shape
    w = np.ones(nq)
    eye = np.eye(nh)
    Lh = np.conj(np.swapaxes(L, 1, 2))                       # [f, q, h]
    for _ in range(iters + 1):
        LW = L * w[None, None, :]
        G = LW @ Lh                                           # [f, h, h]
        lam = damping * np.real(np.trace(G, axis1=1, axis2=2)) / nh
        lam = np.maximum(lam, 1e-12)
        x = np.linalg.solve(G + lam[:, None, None] * eye, D[:, :, None])[:, :, 0]
        M = w[None, :] * np.einsum("fqh,fh->fq", Lh, x)
        E = np.sum(np.abs(M) ** 2, axis=0)
        if E.max() <= 0:
            break
        w = E / E.max() + eps
    return M


def interpolate(d_fit: np.ndarray, h_fit: np.ndarray, h_out: np.ndarray, dt: float,
                q: np.ndarray, h_ref: float, fmax: float, damping: float = 1e-2,
                iters: int = 3, L_cache: dict | None = None) -> tuple[np.ndarray, float]:
    """Fit ``d_fit`` [nh, nt] at offsets ``h_fit``; return (traces at ``h_out``
    [nout, nt], relative rms misfit of the fit)."""
    nh, nt = d_fit.shape
    nfft = int(sfft.next_fast_len(2 * nt, real=True))
    f = np.fft.rfftfreq(nfft, dt)
    bins = np.flatnonzero(f <= fmax)
    D = sfft.rfft(d_fit, n=nfft, axis=-1)[:, bins].T         # [f, h]
    key = (nfft, dt, fmax, tuple(np.round(h_fit, 6)), tuple(np.round(q, 9)), h_ref)
    if L_cache is not None and key in L_cache:
        L = L_cache[key]
    else:
        L = operator(f[bins], h_fit, q, h_ref)
        if L_cache is not None:
            if len(L_cache) > 16:
                L_cache.clear()
            L_cache[key] = L
    M = invert(D, L, damping=damping, iters=iters)
    fit = np.einsum("fhq,fq->fh", L, M)
    den = np.linalg.norm(D)
    misfit = float(np.linalg.norm(fit - D) / den) if den > 0 else 0.0
    Lo = operator(f[bins], h_out, q, h_ref)
    Do = np.einsum("fhq,fq->hf", Lo, M)
    full = np.zeros((len(h_out), nfft // 2 + 1), dtype=np.complex128)
    full[:, bins] = Do
    return sfft.irfft(full, n=nfft, axis=-1)[:, :nt], misfit


# ---------------------------------------------------------------- linear (local slant stack)
def p_axis(p_max: float, fmax: float, width: float, oversample: float = 2.0) -> np.ndarray:
    """Slowness axis |p| <= p_max (s/m) for a window of ``width`` m; dp from the alias
    criterion dp <= 1 / (fmax * width), oversampled."""
    dp = 1.0 / (fmax * max(width, 1e-9) * oversample)
    n = int(np.ceil(2 * p_max / dp)) + 1
    return np.linspace(-p_max, p_max, n)


def linear_operator(freqs: np.ndarray, offsets: np.ndarray, p: np.ndarray,
                    center: float) -> np.ndarray:
    """L[f, h, p] = exp(-i 2 pi f p (h - center))."""
    x = np.asarray(offsets, float) - center
    return np.exp(-2j * np.pi * freqs[:, None, None] * x[None, :, None] * p[None, None, :])


def interpolate_linear(d_fit: np.ndarray, h_fit: np.ndarray, h_out: np.ndarray, dt: float,
                       p: np.ndarray, center: float, fmax: float, damping: float = 1e-3,
                       iters: int = 3, L_cache: dict | None = None) -> tuple[np.ndarray, float]:
    """Local high-resolution linear Radon: fit ``d_fit`` [nh, nt] at ``h_fit`` with plane
    waves t = tau + p (h - center), return (traces at ``h_out``, relative misfit).
    The sparse (IRLS) model weights are shared by all frequencies, so the unaliased
    low frequencies pick the slownesses used at the aliased high frequencies."""
    nh, nt = d_fit.shape
    nfft = int(sfft.next_fast_len(2 * nt, real=True))
    f = np.fft.rfftfreq(nfft, dt)
    bins = np.flatnonzero(f <= fmax)
    D = sfft.rfft(d_fit, n=nfft, axis=-1)[:, bins].T
    key = ("lin", nfft, dt, fmax, tuple(np.round(np.asarray(h_fit) - center, 6)), len(p), p[-1])
    if L_cache is not None and key in L_cache:
        L = L_cache[key]
    else:
        L = linear_operator(f[bins], h_fit, p, center)
        if L_cache is not None:
            if len(L_cache) > 8:
                L_cache.clear()
            L_cache[key] = L
    M = invert(D, L, damping=damping, iters=iters)
    den = np.linalg.norm(D)
    misfit = float(np.linalg.norm(np.einsum("fhq,fq->fh", L, M) - D) / den) if den > 0 else 0.0
    Lo = linear_operator(f[bins], h_out, p, center)
    full = np.zeros((len(h_out), nfft // 2 + 1), dtype=np.complex128)
    full[:, bins] = np.einsum("fhq,fq->hf", Lo, M)
    return sfft.irfft(full, n=nfft, axis=-1)[:, :nt], misfit
