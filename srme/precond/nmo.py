"""Hyperbolic NMO and its inverse with band-limited interpolation.

Traces are Fourier-upsampled by ``upsample`` before linear interpolation, so the
interpolation error at the useful band (< 60 Hz, dt = 4 ms) stays below ~1 %.
"""

from __future__ import annotations

import numpy as np

from ..spectral import upsample as fourier_upsample


def velocity_at(t0: np.ndarray, pairs) -> np.ndarray:
    """Piecewise-linear v(t0) from [[t, v], ...], constant beyond the ends."""
    p = np.asarray(pairs, dtype=np.float64).reshape(-1, 2)
    return np.interp(t0, p[:, 0], p[:, 1])


def moveout_times(t0: np.ndarray, offset: float, pairs) -> np.ndarray:
    v = velocity_at(t0, pairs)
    return np.sqrt(t0**2 + (offset / v) ** 2)


def stretch_weights(t0: np.ndarray, tx: np.ndarray, max_stretch: float) -> np.ndarray:
    """1 where stretch (tx - t0)/t0 < max_stretch, cosine ramp to 0 at 1.5 x max."""
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(t0 > 0, (tx - t0) / t0, np.inf)
    x = np.clip((s - max_stretch) / (0.5 * max_stretch), 0.0, 1.0)
    return 0.5 + 0.5 * np.cos(np.pi * x)


def nmo(traces: np.ndarray, offsets, dt: float, pairs, upsample: int = 4,
        max_stretch: float | None = None, t_start: float = 0.0) -> np.ndarray:
    """Forward NMO: out(t0) = d(sqrt(t0^2 + h^2 / v(t0)^2)). ``traces`` [ntr, nt]."""
    traces = np.atleast_2d(traces)
    ntr, nt = traces.shape
    up = fourier_upsample(traces, upsample)
    tu = t_start + dt / upsample * np.arange(nt * upsample)
    t0 = t_start + dt * np.arange(nt)
    out = np.empty((ntr, nt))
    for i, h in enumerate(np.broadcast_to(np.asarray(offsets, float), (ntr,))):
        tx = moveout_times(t0, h, pairs)
        out[i] = np.interp(tx, tu, up[i], right=0.0)
        if max_stretch is not None and h != 0:
            out[i] *= stretch_weights(t0, tx, max_stretch)
    return out


def inverse_nmo(traces: np.ndarray, offsets, dt: float, pairs, upsample: int = 4,
                t_start: float = 0.0) -> np.ndarray:
    """Inverse NMO: d(t) = c(t0(t)) where t = sqrt(t0^2 + h^2 / v(t0)^2)."""
    traces = np.atleast_2d(traces)
    ntr, nt = traces.shape
    up = fourier_upsample(traces, upsample)
    tu = t_start + dt / upsample * np.arange(nt * upsample)
    t = t_start + dt * np.arange(nt)
    out = np.empty((ntr, nt))
    for i, h in enumerate(np.broadcast_to(np.asarray(offsets, float), (ntr,))):
        tx = np.maximum.accumulate(moveout_times(tu, h, pairs))   # monotone for interp
        t0_of_t = np.interp(t, tx, tu, left=-1.0)
        out[i] = np.where(t0_of_t >= tu[0], np.interp(t0_of_t, tu, up[i], right=0.0), 0.0)
    return out
