"""Frequency band limits: adapt only inside [fmin, fmax], pass the rest through.

``split(x)`` returns the in-band part ``B x`` (zero-phase band-pass, cosine
tapers of ``taper`` Hz outside [fmin, fmax], applied on a zero-padded FFT along
time) and the remainder ``x - B x``; the two always sum to ``x`` exactly. A
step run on in-band inputs is combined as

    matched = step(B D, B M) + (M - B M),

so the out-of-band part of the model passes through unchanged.
"""

from __future__ import annotations

import numpy as np


def response(nfft: int, dt: float, fmin: float | None, fmax: float | None,
             taper: float) -> np.ndarray:
    """B(f) on the rfft grid: 1 in [fmin, fmax], cosine ramps to 0 over ``taper`` Hz."""
    f = np.fft.rfftfreq(nfft, dt)
    b = np.ones_like(f)
    if fmin is not None and fmin > 0:
        u = np.clip((f - (fmin - taper)) / taper, 0, 1) if taper > 0 else (f >= fmin) * 1.0
        b *= 0.5 - 0.5 * np.cos(np.pi * u)
    if fmax is not None:
        u = np.clip(((fmax + taper) - f) / taper, 0, 1) if taper > 0 else (f <= fmax) * 1.0
        b *= 0.5 - 0.5 * np.cos(np.pi * u)
    return b


def bandpass(x: np.ndarray, dt: float, fmin: float | None, fmax: float | None,
             taper: float = 2.0) -> np.ndarray:
    x = np.asarray(x, np.float64)
    nt = x.shape[-1]
    nfft = int(2 ** np.ceil(np.log2(2 * nt)))
    B = response(nfft, dt, fmin, fmax, taper)
    return np.fft.irfft(np.fft.rfft(x, nfft, axis=-1) * B, nfft, axis=-1)[..., :nt]


def split(x: np.ndarray, dt: float, fmin: float | None, fmax: float | None,
          taper: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """(in-band, out-of-band) with in + out == x exactly."""
    xin = bandpass(x, dt, fmin, fmax, taper)
    return xin, np.asarray(x, np.float64) - xin
