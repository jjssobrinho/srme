"""Time <-> frequency helpers shared by precondition and predict.

Convention: X(f) = sum_t x(t) exp(-i 2 pi f t) (numpy rfft), with the time of
sample 0 equal to ``t0``. Zero padding to ``nfft >= pad_factor * ns`` keeps the
circular convolutions done in the frequency domain free of wrap-around for
products of two records (the result is at most 2 * ns - 1 samples long).
"""

from __future__ import annotations

import numpy as np
from scipy import fft as sfft


def nfft_for(ns: int, pad_factor: float = 2.0) -> int:
    return int(sfft.next_fast_len(int(np.ceil(pad_factor * ns)), real=True))


def freq_bins(nfft: int, dt: float, fmin: float, fmax: float) -> tuple[np.ndarray, np.ndarray]:
    """Indices into the rfft axis and their frequencies (Hz) for fmin <= f <= fmax."""
    f = np.fft.rfftfreq(nfft, dt)
    idx = np.flatnonzero((f >= fmin - 1e-9) & (f <= fmax + 1e-9))
    return idx, f[idx]


def to_freq(x: np.ndarray, nfft: int, bins: np.ndarray | None = None,
            t0: float = 0.0, dt: float = 1.0) -> np.ndarray:
    """rfft along the last axis (complex128), optionally keeping only ``bins``.
    A nonzero ``t0`` is folded into the phase so the spectrum refers to t = 0."""
    X = sfft.rfft(np.asarray(x, dtype=np.float64), n=nfft, axis=-1)
    if bins is not None:
        X = X[..., bins]
    if t0:
        f = np.fft.rfftfreq(nfft, dt)
        f = f if bins is None else f[bins]
        X = X * np.exp(-2j * np.pi * f * t0)
    return X


def to_time(X: np.ndarray, nfft: int, ns: int, bins: np.ndarray | None = None,
            t0: float = 0.0, dt: float = 1.0) -> np.ndarray:
    """Inverse of :func:`to_freq`; bins not given are zero. Returns float64 [..., ns]."""
    X = np.asarray(X)
    nf = nfft // 2 + 1
    if t0:
        f = np.fft.rfftfreq(nfft, dt)
        f = f if bins is None else f[bins]
        X = X * np.exp(2j * np.pi * f * t0)
    if bins is not None:
        full = np.zeros(X.shape[:-1] + (nf,), dtype=np.complex128)
        full[..., bins] = X
        X = full
    return sfft.irfft(X, n=nfft, axis=-1)[..., :ns]


def upsample(x: np.ndarray, factor: int) -> np.ndarray:
    """Band-limited (Fourier) upsampling along the last axis; ns -> ns * factor."""
    if factor == 1:
        return np.asarray(x, dtype=np.float64)
    ns = x.shape[-1]
    n2 = 2 * ns                                   # pad to limit wrap-around ringing
    X = sfft.rfft(np.asarray(x, dtype=np.float64), n=n2, axis=-1)
    y = sfft.irfft(X, n=n2 * factor, axis=-1) * factor
    return y[..., :ns * factor]
