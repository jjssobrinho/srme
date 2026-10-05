"""QC mute: remove everything above the first water-bottom multiple.

The curve is piecewise linear in offset (m) -> time (s), constant beyond its
ends. ``side`` sets where the cosine taper of ``taper`` seconds lies:

* ``after`` (default): weight 0 for t <= t_mute(h), ramp to 1 at t_mute + taper.
  Nothing above the curve survives, so the reference model error (~ -25 dB
  before ~1.2 s in ``mult``) is excluded.
* ``before``: ramp from t_mute - taper to 1 at t_mute.
* ``centered``: ramp over t_mute -+ taper / 2.

The same weights are applied to every compared dataset.
"""

from __future__ import annotations

import numpy as np

DEFAULT_CURVE = [[150, 1.147], [500, 1.188], [1000, 1.316], [1500, 1.506],
                 [1680, 1.586], [2000, 1.731], [2500, 1.959], [2975, 2.175]]


def mute_times(offsets, curve) -> np.ndarray:
    c = np.asarray(curve, float)
    return np.interp(np.abs(np.asarray(offsets, float)), c[:, 0], c[:, 1])


def weights(offsets, nt: int, dt: float, curve, taper: float = 0.08,
            side: str = "after", t0: float = 0.0) -> np.ndarray:
    """Mute weights [n_offsets, nt]."""
    tm = mute_times(offsets, curve)[:, None]
    start = {"after": tm, "before": tm - taper, "centered": tm - taper / 2}[side]
    t = t0 + dt * np.arange(nt)[None, :]
    x = np.clip((t - start) / max(taper, 1e-12), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)
