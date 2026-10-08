"""Overlapping windows and 2D patches forming an exact partition of unity.

Raw windows are Hann (sin^2) bumps of ``length`` samples placed every
``hop = length * (1 - overlap)`` samples so that they cover [0, n); the
normalised tapers ``w_i / sum_j w_j`` sum to one at every sample, edges
included, so blending identically-filtered windows reconstructs the input
exactly. The raw bumps are also returned: they weight the least-squares
estimation (down-weighting window edges).

2D patches are products of a trace-axis and a time-axis window set:
:func:`extract` cuts one patch (optionally with a halo of true neighbours along
time, for filters), :func:`overlap_add` blends processed patches back with the
normalised tapers, and :func:`field` spreads one value per patch into a smooth
per-sample field. An identity operator is reconstructed exactly by both.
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


def make_2d(shape, win_x: int, win_t: int, overlap_x: float = 0.5,
            overlap_t: float = 0.5) -> tuple[Windows, Windows]:
    """(trace windows, time windows) for an array [ntr, nt]."""
    ntr, nt = shape
    return make(ntr, win_x, overlap_x), make(nt, win_t, overlap_t)


def extract(a: np.ndarray, wx: Windows, wt: Windows, ix: int, it: int,
            halo_t: int = 0) -> np.ndarray:
    """Patch (ix, it) of ``a`` [ntr, nt], extended by ``halo_t`` samples on both
    time sides with the true neighbours (zeros beyond the record)."""
    xa, xb, ta, tb = wx.starts[ix], wx.stops[ix], wt.starts[it], wt.stops[it]
    if halo_t == 0:
        return np.asarray(a[xa:xb, ta:tb])
    ap = np.pad(np.asarray(a[xa:xb]), ((0, 0), (halo_t, halo_t)))
    return ap[:, ta:tb + 2 * halo_t]


def overlap_add(pieces, wx: Windows, wt: Windows, shape) -> np.ndarray:
    """sum_W taper_W * piece_W, ``pieces[ix][it]`` of the patch shape (no halo)."""
    out = np.zeros(shape)
    for ix in range(len(wx)):
        xa, xb = wx.starts[ix], wx.stops[ix]
        for it in range(len(wt)):
            ta, tb = wt.starts[it], wt.stops[it]
            out[xa:xb, ta:tb] += (wx.norm[ix, xa:xb, None] * wt.norm[it, None, ta:tb]
                                  * pieces[ix][it])
    return out


def field(values: np.ndarray, wx: Windows, wt: Windows) -> np.ndarray:
    """Per-sample field [..., ntr, nt] = sum_W taper_W * values[..., ix, it] (values
    [..., nwx, nwt], any dtype). Constant values give a constant field exactly."""
    v = np.asarray(values)
    return np.einsum("...ij,ix,jt->...xt", v, wx.norm, wt.norm)
