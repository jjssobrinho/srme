"""``wavelet_unary_wiener``: unary (one complex coefficient) Wiener matching per
frequency band and per (trace x time) window.

The data and the model are decomposed with the analytic log-spaced filter bank
of :mod:`srme.adapt.transforms` (tight frame, exact reconstruction). In band j
and window W, one complex coefficient (amplitude + constant phase) solves

    a_{j,W} = sum_W w^2 conj(m_j) d_j / (sum_W w^2 |m_j|^2 + lambda_j),
    lambda_j = damping * E_{j,W} + damping_floor * mean_W' E_{j,W'},

with w the raw (Hann) window weights and E the weighted model energy. Gains are
optionally limited (``gain_clip`` on |a|, ``max_phase`` on arg a) and smoothed
over neighbouring windows (``smooth``), spread into a per-sample field with the
partition-of-unity tapers, applied to the model coefficients and synthesised:

    matched = synthesis(a_j(x, t) * m_j).

Identity coefficients (a = 1) reproduce the model exactly. A per-band unary
filter corrects amplitude and phase errors that vary with frequency, time and
offset, with far fewer degrees of freedom than a multi-tap filter, so it is a
gentle refinement after an L2 match.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import patches as win
from .. import safeguards
from ..transforms import FilterBank
from . import register


@dataclass
class Params:
    nbands: int = 5
    fmin: float = 8.0                # Hz, first band centre
    fmax: float = 50.0               # Hz, last band centre
    win_t: float = 0.5               # s
    win_x: int = 16                  # traces
    overlap_t: float = 0.5
    overlap_x: float = 0.5
    damping: float = 1e-3
    damping_floor: float = 1e-3
    gain_clip: list[float] | None = None   # [lo, hi] on |a|
    max_phase: float | None = None         # degrees, |arg a| limit
    smooth: list[int] | None = None        # [nx, nt] windows


def _check(p: Params) -> None:
    if p.nbands < 1 or not 0 < p.fmin <= p.fmax:
        raise ValueError("nbands >= 1 and 0 < fmin <= fmax required")
    if p.win_t <= 0 or p.win_x < 1:
        raise ValueError("win_t > 0 and win_x >= 1 required")
    if not (0 <= p.overlap_t < 1 and 0 <= p.overlap_x < 1):
        raise ValueError("overlaps must be in [0, 1)")
    if p.damping < 0 or p.damping_floor < 0:
        raise ValueError("damping and damping_floor must be >= 0")
    if p.gain_clip is not None and (len(p.gain_clip) != 2 or not 0 <= p.gain_clip[0] < p.gain_clip[1]):
        raise ValueError("gain_clip must be [lo, hi] with 0 <= lo < hi")
    if p.max_phase is not None and not 0 <= p.max_phase <= 180:
        raise ValueError("max_phase must be in [0, 180] degrees")
    if p.smooth is not None and (len(p.smooth) != 2 or min(p.smooth) < 1):
        raise ValueError("smooth must be [nx, nt] window counts >= 1")


@register("wavelet_unary_wiener", Params, check=_check)
def wavelet_unary_wiener(D, M, ctx, p: Params):
    ntr, nt = D.shape
    fb = FilterBank(nt, ctx.dt, p.nbands, p.fmin, p.fmax)
    cd = fb.analysis(D)                                      # [nb, ntr, nfft]
    cm = fb.analysis(M)
    wx = win.make(ntr, p.win_x, p.overlap_x)
    wt = win.make(nt, max(2, int(round(p.win_t / ctx.dt))), p.overlap_t)
    # weighted sums over each window: S[j, ix, it] = sum_x sum_t wx^2 wt^2 (.)
    WX, WT = wx.raw ** 2, wt.raw ** 2
    cdn, cmn = cd[..., :nt], cm[..., :nt]
    E = np.einsum("ix,jt,bxt->bij", WX, WT, np.abs(cmn) ** 2)
    C = np.einsum("ix,jt,bxt->bij", WX, WT, np.conj(cmn) * cdn)
    a = np.zeros(E.shape, complex)
    live = E > 0
    for j in range(fb.psi.shape[0]):
        lj = live[j]
        if not lj.any():
            continue
        lam = p.damping * E[j] + p.damping_floor * float(np.mean(E[j][lj]))
        a[j][lj] = C[j][lj] / (E[j][lj] + lam[lj])
    gain_raw = np.abs(a)
    if p.gain_clip is not None:
        a = a * safeguards.clip_gain(np.abs(a), *p.gain_clip)
    if p.max_phase is not None:
        ph = np.clip(np.angle(a), -np.deg2rad(p.max_phase), np.deg2rad(p.max_phase))
        a = np.abs(a) * np.exp(1j * ph)
    if p.smooth is not None:
        a = safeguards.smooth_params(a, p.smooth, axes=(1, 2), live=live.any(axis=0))
    field = win.field(a, wx, wt)                             # [nb, ntr, nt]
    full = np.concatenate([field, np.repeat(field[..., -1:], fb.nfft - nt, axis=-1)], axis=-1)
    matched = fb.synthesis(full * cm)
    return matched, {"gain": np.abs(a).astype(np.float32),
                     "phase_deg": np.rad2deg(np.angle(a)).astype(np.float32),
                     "gain_before_clip": gain_raw.astype(np.float32),
                     "band_centres_hz": fb.centres,
                     "energy_model": E.astype(np.float32)}
