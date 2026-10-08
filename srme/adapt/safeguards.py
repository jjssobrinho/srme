"""Gain safeguards shared by the adaptive steps.

* :func:`clip_gain`: scale factors that bring per-window gains into [lo, hi]
  (gain = rms(matched) / rms(model) in the window, or the modulus of a unary
  coefficient). Windows without energy (gain 0) are left alone.
* :func:`smooth_params`: moving average of per-window parameters over
  neighbouring windows (filter coefficients, complex gains), averaging only over
  live windows so dead windows (no prediction energy, all zeros) neither pull
  their neighbours down nor get filled in.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def clip_gain(gain, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    """Factors s with s * gain = clip(gain, lo, hi) (1 where gain is 0)."""
    g = np.asarray(gain, float)
    c = np.clip(g, lo if lo is not None else -np.inf, hi if hi is not None else np.inf)
    return np.where(g > 0, c / np.where(g > 0, g, 1.0), 1.0)


def smooth_params(values, size, axes=(0, 1), live=None) -> np.ndarray:
    """Moving average of ``values`` over ``size`` windows along ``axes`` (one size
    per axis; 1 = no smoothing), restricted to ``live`` windows (bool over ``axes``;
    default: windows whose parameters are not all zero). Real or complex."""
    v = np.asarray(values)
    axes = tuple(a % v.ndim for a in axes)
    size = tuple(int(s) for s in np.broadcast_to(size, (len(axes),)))
    if all(s <= 1 for s in size):
        return v.copy()
    other = tuple(a for a in range(v.ndim) if a not in axes)
    if live is None:
        live = np.any(v != 0, axis=other) if other else v != 0
    live = np.asarray(live, float)
    full = [1] * v.ndim
    for a, s in zip(axes, size):
        full[a] = s
    shape = [v.shape[a] if a in axes else 1 for a in range(v.ndim)]
    lw = live.reshape(shape)

    def avg(x):
        return uniform_filter(x * lw, size=full, mode="nearest")

    den = uniform_filter(lw, size=full, mode="nearest")
    num = avg(v.real) + 1j * avg(v.imag) if np.iscomplexobj(v) else avg(v.astype(float))
    out = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
    return (out * (lw > 0)).astype(np.result_type(v, float))
