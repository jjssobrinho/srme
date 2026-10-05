"""Direct-wave removal.

* ``exact``: the modelling provides the direct wave of every shot (it depends on
  offset only): ``fs_direct = scale * shotwat`` with scale = 0.5 * 1e6 (the 0.5
  from the mirror formulation, 1e6 from the SU amplitude scaling). Removal is a
  subtraction, exact up to float32 rounding.
* ``mute``: generic fallback — zero everything above
  ``t = |offset| / v + shift`` with a cosine ramp of ``taper`` seconds. It also
  removes anything else above that line (e.g. the early water-bottom
  reflection at far offsets, where it approaches the direct arrival).
"""

from __future__ import annotations

import numpy as np


def remove_exact(cube: np.ndarray, shotwat: np.ndarray, scale: float) -> np.ndarray:
    """``cube[shot, chan, t] - scale * shotwat[chan, t]`` (float64 arithmetic)."""
    if cube.shape[1:] != shotwat.shape:
        raise ValueError(f"shotwat {shotwat.shape} vs cube gathers {cube.shape[1:]}")
    return (cube.astype(np.float64) - scale * shotwat.astype(np.float64)[None]).astype(np.float32)


def linear_mute_weights(offsets: np.ndarray, nt: int, dt: float, velocity: float,
                        shift: float, taper: float, t0: float = 0.0) -> np.ndarray:
    """Weights [nchan, nt]: 0 above the line, cosine ramp of ``taper`` s, then 1."""
    t = t0 + dt * np.arange(nt)
    tm = np.abs(np.asarray(offsets, float))[:, None] / velocity + shift
    x = (t[None, :] - tm) / max(taper, 1e-12)
    return np.where(x <= 0, 0.0, np.where(x >= 1, 1.0, 0.5 - 0.5 * np.cos(np.pi * x)))


def remove_mute(cube: np.ndarray, offsets, dt, velocity, shift, taper, t0=0.0) -> np.ndarray:
    w = linear_mute_weights(offsets, cube.shape[-1], dt, velocity, shift, taper, t0)
    return (cube * w[None]).astype(np.float32)
