"""Zones (time / |offset| ranges) where a step acts, and the primary-protection mask.

Zone: Z in [0, 1], 1 inside [tmin, tmax] x [hmin, hmax] (None = unbounded), cosine
ramps of ``taper_t`` / ``taper_h`` *inside* the edges. Outside the zone the step's
result is replaced by the incoming model (``outside: model``) or by zero
(``outside: zero``):

    matched = Z * step + (1 - Z) * M          (model)
    matched = Z * step                         (zero)

Protection mask: 0 above a time-offset curve (e.g. the first water-bottom
multiple, where only primaries exist), or above per-trace times, ramping to 1 over
``taper`` s below it; the matched multiples are multiplied by it, so nothing is
subtracted above.
"""

from __future__ import annotations

import numpy as np

from ..qc import mute


def ramp(x, lo, hi, taper):
    """1 inside [lo, hi] (None = unbounded), cosine ramps of ``taper`` inside the edges."""
    w = np.ones_like(np.asarray(x, float))
    for edge, sign in ((lo, 1.0), (hi, -1.0)):
        if edge is None:
            continue
        u = sign * (np.asarray(x, float) - edge)
        r = np.clip(u / taper, 0.0, 1.0) if taper > 0 else (u >= 0).astype(float)
        w = w * (0.5 - 0.5 * np.cos(np.pi * r))
    return w


def weights(offsets, nt: int, dt: float, t0: float = 0.0, tmin=None, tmax=None,
            hmin=None, hmax=None, taper_t: float = 0.1, taper_h: float = 200.0) -> np.ndarray:
    """Z[trace, t] for traces of the given offsets."""
    t = t0 + dt * np.arange(nt)
    wt = ramp(t, tmin, tmax, taper_t)
    wh = ramp(np.abs(np.asarray(offsets, float)), hmin, hmax, taper_h)
    return wh[:, None] * wt[None, :]


def apply(step_out, M, Z, outside: str = "model") -> np.ndarray:
    """Combine a step's output with the incoming model M through zone weights Z."""
    out = (Z * step_out).astype(np.float32)
    if outside == "model":
        out = out + ((1 - Z) * M).astype(np.float32)
    return out


def protect_mask_times(times, nt: int, dt: float, taper: float = 0.08,
                       t0: float = 0.0) -> np.ndarray:
    """0 for t <= times[i], cosine ramp to 1 at times[i] + taper; [trace, t]."""
    tm = np.asarray(times, float)[:, None]
    t = t0 + dt * np.arange(nt)[None, :]
    x = np.clip((t - tm) / max(taper, 1e-12), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def protect_mask(offsets, nt: int, dt: float, curve, taper: float = 0.08,
                 t0: float = 0.0) -> np.ndarray:
    """0 for t <= t_curve(|h|), cosine ramp to 1 at t_curve + taper; [trace, t]
    (the QC mute with side ``after``)."""
    return protect_mask_times(mute.mute_times(offsets, curve), nt, dt, taper, t0)
