"""Overlapping windows forming an exact partition of unity.

Raw windows are Hann (sin^2) bumps of ``length`` samples placed every
``hop = length * (1 - overlap)`` samples so that they cover [0, n); the
normalised tapers ``w_i / sum_j w_j`` sum to one at every sample, edges
included, so blending identically-filtered windows reconstructs the input
exactly. The raw bumps are also returned: they weight the least-squares
estimation (down-weighting window edges).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Windows:
    starts: np.ndarray       # [nwin] first sample of each support
    stops: np.ndarray        # [nwin] one past the last sample
    raw: np.ndarray          # [nwin, n] Hann bumps (zero outside the support)
    norm: np.ndarray         # [nwin, n] partition of unity

    def __len__(self) -> int:
        return len(self.starts)


def make(n: int, length: int, overlap: float = 0.5) -> Windows:
    if n <= 0:
        raise ValueError("n must be positive")
    length = int(min(max(length, 1), n))
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    hop = max(1, int(round(length * (1 - overlap))))
    starts = list(range(0, max(n - length, 0) + 1, hop))
    if starts[-1] + length < n:
        starts.append(n - length)                     # last window flush with the end
    starts = np.array(sorted(set(starts)))
    stops = starts + length
    raw = np.zeros((len(starts), n))
    # Hann bump that is strictly positive on the support (no zero end samples)
    bump = np.sin(np.pi * (np.arange(length) + 0.5) / length) ** 2
    for i, a in enumerate(starts):
        raw[i, a:a + length] = bump
    total = raw.sum(axis=0)
    if np.any(total <= 0):
        raise AssertionError("windows do not cover the axis")
    return Windows(starts, stops, raw, raw / total[None, :])
