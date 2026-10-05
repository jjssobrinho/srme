"""Source wavelet and ghost models (time and frequency domain)."""

from __future__ import annotations

import numpy as np


def ricker(t: np.ndarray, f0: float) -> np.ndarray:
    """Zero-phase Ricker with peak frequency f0, centred at t = 0."""
    a = (np.pi * f0 * np.asarray(t)) ** 2
    return (1 - 2 * a) * np.exp(-a)


def ricker_spectrum(f: np.ndarray, f0: float) -> np.ndarray:
    """Fourier transform of :func:`ricker` (real, zero phase), unit dt scaling:
    R(f) = 2 f^2 / (sqrt(pi) f0^3) exp(-f^2 / f0^2)."""
    f = np.asarray(f, dtype=np.float64)
    return 2 * f**2 / (np.sqrt(np.pi) * f0**3) * np.exp(-(f / f0) ** 2)


def ghost(f: np.ndarray, depth: float, velocity: float = 1500.0) -> np.ndarray:
    """Vertical-incidence ghost operator 1 - exp(-i 2 pi f tau), tau = 2 depth / v
    (free-surface reflection coefficient -1). |ghost| = 2 |sin(pi f tau)|."""
    tau = 2.0 * depth / velocity
    return 1.0 - np.exp(-2j * np.pi * np.asarray(f, dtype=np.float64) * tau)
