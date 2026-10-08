"""Frozen reference: the ``adapt`` pass engine as of commit 42dc6a6, before the
refactor into a chain of steps. Used only by the regression tests (the new
``l2_local`` chain must reproduce it). Do not modify.

``legacy_matched(passes, target, preds, offsets, dt, t0)`` returns the matched
prediction (before ``subtract_scale``) and the per-pass matched cubes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import hilbert

from srme.adapt import matching
from srme.adapt import patches as win


@dataclass
class PassCfg:
    name: str | None = None
    method: str = "l2"
    domain: str = "shot"
    regressors: list[str] = field(default_factory=lambda: ["pred"])
    target: str = "data"
    filter_len: float = 0.06
    win_t: float = 0.5
    win_x: int = 32
    overlap_t: float = 0.5
    overlap_x: float = 0.5
    damping: float = 1e-3
    damping_floor: float = 1e-3
    l1_iters: int = 10
    l1_eps: float = 0.03
    tmin: float | None = None
    tmax: float | None = None
    hmin: float | None = None
    hmax: float | None = None
    zone_taper_t: float = 0.1
    zone_taper_h: float = 200.0
    max_gain: float | None = None
    max_energy_ratio: float | None = None
    gain_mode: str = "total"
    extra_damping: float = 1.0


def pass_params(pc: PassCfg, dt: float) -> matching.Params:
    return matching.Params(half_len=max(1, int(round(pc.filter_len / 2 / dt))),
                           win_t=max(2, int(round(pc.win_t / dt))), win_x=pc.win_x,
                           overlap_t=pc.overlap_t, overlap_x=pc.overlap_x, damping=pc.damping,
                           damping_floor=pc.damping_floor, norm=pc.method,
                           l1_iters=pc.l1_iters, l1_eps=pc.l1_eps, max_gain=pc.max_gain,
                           max_energy_ratio=pc.max_energy_ratio, gain_mode=pc.gain_mode,
                           extra_damping=pc.extra_damping)


def _ramp(x, lo, hi, taper):
    w = np.ones_like(np.asarray(x, float))
    for edge, sign in ((lo, 1.0), (hi, -1.0)):
        if edge is None:
            continue
        u = sign * (np.asarray(x, float) - edge)
        r = np.clip(u / taper, 0.0, 1.0) if taper > 0 else (u >= 0).astype(float)
        w = w * (0.5 - 0.5 * np.cos(np.pi * r))
    return w


def zone_weights(pc: PassCfg, offsets, nt: int, dt: float, t0: float = 0.0) -> np.ndarray:
    t = t0 + dt * np.arange(nt)
    wt = _ramp(t, pc.tmin, pc.tmax, pc.zone_taper_t)
    wh = _ramp(np.abs(np.asarray(offsets, float)), pc.hmin, pc.hmax, pc.zone_taper_h)
    return wh[:, None] * wt[None, :]


def rotate90(cube: np.ndarray) -> np.ndarray:
    return np.imag(hilbert(np.asarray(cube, np.float64), axis=-1)).astype(np.float32)


def match_cube(target, regs, p: matching.Params, domain: str):
    ns, nc, nt = target.shape
    ngather = ns if domain == "shot" else nc
    ntr = nc if domain == "shot" else ns
    wt = win.make(nt, p.win_t, p.overlap_t)
    wx = win.make(ntr, p.win_x, p.overlap_x)
    out = np.zeros(target.shape, np.float32)

    def get(a, k):
        return np.asarray(a[k] if domain == "shot" else a[:, k])

    for k in range(ngather):
        m, _ = matching.match_gather(get(target, k), [get(r, k) for r in regs], p, wt, wx)
        if domain == "shot":
            out[k] = m
        else:
            out[:, k] = m
    return out


def legacy_matched(passes: list[dict], target, preds: dict, offsets, dt: float,
                   t0: float = 0.0):
    target = np.asarray(target)
    rotated: dict = {}
    matched = None
    per_pass = []
    for i, raw in enumerate(passes):
        pc = PassCfg(**raw)
        p = pass_params(pc, dt)
        regs = []
        for r in pc.regressors:
            src, _, tr = r.partition(":")
            base = matched if src == "previous" else preds[src]
            if tr == "hilbert":
                key = f"{src}:{i}" if src == "previous" else src
                if key not in rotated:
                    rotated[key] = rotate90(base)
                base = rotated[key]
            regs.append(base)
        tgt = target if pc.target == "data" else target - matched
        m_i = match_cube(tgt, regs, p, pc.domain)
        if any(v is not None for v in (pc.tmin, pc.tmax, pc.hmin, pc.hmax)):
            Z = zone_weights(pc, offsets, target.shape[-1], dt, t0)[None]
            m_i = (Z * m_i).astype(np.float32)
            if pc.target == "data" and matched is not None:
                m_i = m_i + ((1 - Z) * matched).astype(np.float32)
        matched = m_i if pc.target == "data" else matched + m_i
        per_pass.append(matched)
    return matched, per_pass
