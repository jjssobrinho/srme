"""L2 (and hybrid L1) matching-filter steps.

``l2_local``: one short non-causal filter per regressor and per sliding
(trace x time) window, fitted jointly, blended with partition-of-unity tapers
(:mod:`srme.adapt.matching`; numerically identical to the former adapt passes).
Optional safeguards: ``gain_clip`` brings each window's gain
rms(matched) / rms(first regressor) into [lo, hi]; ``smooth`` averages the filter
coefficients over [nx, nt] neighbouring windows.

``l2_global``: one filter per regressor for the whole gather (uniform weights).

Regressors: ``model`` (the incoming model M), ``pred`` (the raw SRME
prediction), ``<step>[@variant]`` (another prediction), each optionally
``:hilbert`` (90-degree phase rotation along time). Targets: ``data`` (match to
D; the result replaces M) or ``residual`` (match to D - M; the result is added
to M — cascaded subtraction).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import hilbert

from .. import matching
from .. import patches as win
from .. import safeguards
from . import register


def rotate90(a: np.ndarray) -> np.ndarray:
    """90-degree phase rotation along time (imaginary part of the analytic signal)."""
    return np.imag(hilbert(np.asarray(a, np.float64), axis=-1)).astype(np.float32)


def aux_names(p) -> list[str]:
    return sorted({r.partition(":")[0] for r in p.regressors} - {"model", "pred"})


def _check_common(p) -> None:
    if not p.regressors:
        raise ValueError("regressors must not be empty")
    for r in p.regressors:
        src, _, tr = r.partition(":")
        if tr not in ("", "hilbert"):
            raise ValueError(f"unknown transform '{tr}' in regressor '{r}'")
        if src == "previous":
            raise ValueError("regressor 'previous' is now 'model' (the incoming model)")
        if src not in ("model", "pred"):
            from ...config import STEPS
            if src.split("@", 1)[0] not in STEPS:
                raise ValueError(f"regressor '{r}': '{src}' is not a step name (optionally @variant)")
    if p.target not in ("data", "residual"):
        raise ValueError("target must be data|residual")
    if p.filter_len <= 0:
        raise ValueError("filter_len must be > 0")
    if p.damping < 0 or p.extra_damping <= 0:
        raise ValueError("damping must be >= 0 and extra_damping > 0")


def regressors(names, M, ctx) -> list[np.ndarray]:
    out = []
    for r in names:
        src, _, tr = r.partition(":")
        base = M if src == "model" else ctx.aux[src]
        out.append(rotate90(base) if tr == "hilbert" else base)
    return out


def _target(D, M, p):
    return D if p.target == "data" else (D - M).astype(np.float32)


def _finish(D, M, m, p):
    m = np.asarray(m).astype(np.float32)
    return m if p.target == "data" else M + m


# ------------------------------------------------------------------ l2_local
@dataclass
class LocalParams:
    method: str = "l2"               # l2 | l1 (IRLS hybrid)
    regressors: list[str] = field(default_factory=lambda: ["model"])
    target: str = "data"             # data | residual
    filter_len: float = 0.06         # s
    win_t: float = 0.5               # s
    win_x: int = 32                  # traces
    overlap_t: float = 0.5
    overlap_x: float = 0.5
    damping: float = 1e-3
    damping_floor: float = 1e-3
    l1_iters: int = 10
    l1_eps: float = 0.03
    # per-window caps (filters scaled down): rms(matched) <= max_gain * rms(regressor),
    # rms(matched) <= max_energy_ratio * rms(data); None = off
    max_gain: float | None = None
    max_energy_ratio: float | None = None
    gain_mode: str = "total"         # total | each (per regressor)
    extra_damping: float = 1.0       # damping multiplier for regressors after the first
    gain_clip: list[float] | None = None   # [lo, hi] window gain range (two-sided); None = off
    smooth: list[int] | None = None        # [nx, nt] windows to average filters over; None = off


def _check_local(p: LocalParams) -> None:
    _check_common(p)
    if p.method not in ("l2", "l1"):
        raise ValueError("method must be l2|l1")
    if p.win_t <= 0 or p.win_x < 1:
        raise ValueError("win_t > 0 and win_x >= 1 required")
    if not (0 <= p.overlap_t < 1 and 0 <= p.overlap_x < 1):
        raise ValueError("overlaps must be in [0, 1)")
    if p.l1_iters < 1 or p.l1_eps <= 0:
        raise ValueError("l1_iters >= 1 and l1_eps > 0 required")
    if p.gain_mode not in ("total", "each"):
        raise ValueError("gain_mode must be total|each")
    for nm in ("max_gain", "max_energy_ratio"):
        v = getattr(p, nm)
        if v is not None and v <= 0:
            raise ValueError(f"{nm} must be > 0")
    if p.gain_clip is not None and (len(p.gain_clip) != 2 or not 0 <= p.gain_clip[0] < p.gain_clip[1]):
        raise ValueError("gain_clip must be [lo, hi] with 0 <= lo < hi")
    if p.smooth is not None and (len(p.smooth) != 2 or min(p.smooth) < 1):
        raise ValueError("smooth must be [nx, nt] window counts >= 1")


def matching_params(p: LocalParams, dt: float) -> matching.Params:
    return matching.Params(half_len=max(1, int(round(p.filter_len / 2 / dt))),
                           win_t=max(2, int(round(p.win_t / dt))), win_x=p.win_x,
                           overlap_t=p.overlap_t, overlap_x=p.overlap_x, damping=p.damping,
                           damping_floor=p.damping_floor, norm=p.method,
                           l1_iters=p.l1_iters, l1_eps=p.l1_eps, max_gain=p.max_gain,
                           max_energy_ratio=p.max_energy_ratio, gain_mode=p.gain_mode,
                           extra_damping=p.extra_damping)


@register("l2_local", LocalParams, aux=aux_names, check=_check_local)
def l2_local(D, M, ctx, p: LocalParams):
    mp = matching_params(p, ctx.dt)
    ntr, nt = D.shape
    wt = win.make(nt, mp.win_t, mp.overlap_t)
    wx = win.make(ntr, mp.win_x, mp.overlap_x)
    regs = regressors(p.regressors, M, ctx)
    tgt = _target(D, M, p)
    st: dict = {}
    if p.gain_clip is None and p.smooth is None:
        m, filt = matching.match_gather(tgt, regs, mp, wt, wx, st)
    else:
        filt = matching.estimate_filters(tgt, regs, mp, wt, wx, st)
        if p.gain_clip is not None:
            g = matching.window_gains(regs, filt, mp, wt, wx)
            filt = filt * safeguards.clip_gain(g, *p.gain_clip)[:, :, None, None]
            st["gain_before_clip"] = g
        if p.smooth is not None:
            filt = safeguards.smooth_params(filt, p.smooth, axes=(0, 1))
        m = matching.blend(regs, filt, mp, wt, wx)
    diag = {"filters": filt.astype(np.float32),
            "lags": np.arange(-mp.half_len, mp.half_len + 1),
            "windows": st.get("windows", 0), "windows_capped_gain": st.get("capped_gain", 0),
            "windows_capped_energy": st.get("capped_energy", 0)}
    if "gain_before_clip" in st:
        diag["gain_before_clip"] = st["gain_before_clip"].astype(np.float32)
    return _finish(D, M, m, p), diag


# ------------------------------------------------------------------ l2_global
@dataclass
class GlobalParams:
    regressors: list[str] = field(default_factory=lambda: ["model"])
    target: str = "data"
    filter_len: float = 0.06         # s
    damping: float = 1e-3            # relative to the mean diagonal of the normal matrix
    extra_damping: float = 1.0


@register("l2_global", GlobalParams, aux=aux_names, check=_check_common)
def l2_global(D, M, ctx, p: GlobalParams):
    L = max(1, int(round(p.filter_len / 2 / ctx.dt)))
    nk = 2 * L + 1
    regs = regressors(p.regressors, M, ctx)
    tgt = np.asarray(_target(D, M, p), np.float64)
    X = np.concatenate([matching.lagged(np.asarray(r, np.float64), L) for r in regs], axis=2)
    R = np.einsum("xtk,xtj->kj", X, X)
    c = np.einsum("xtk,xt->k", X, tgt)
    dg = float(np.mean(np.diag(R)[:nk]))
    if dg <= 0:
        filt = np.zeros((len(regs), nk))
        m = np.zeros(D.shape)
    else:
        eye = np.diag(np.concatenate([np.ones(nk)] + [np.full(nk, p.extra_damping)] * (len(regs) - 1)))
        coef = np.linalg.solve(R + p.damping * dg * eye, c)
        m = np.einsum("xtk,k->xt", X, coef)
        filt = matching.to_lags(coef.reshape(len(regs), nk))
    e0 = float(np.sum(np.square(regs[0], dtype=np.float64)))
    gain = float(np.sqrt(np.sum(m * m) / e0)) if e0 > 0 else 0.0
    return _finish(D, M, m, p), {"filters": filt.astype(np.float32),
                                 "lags": np.arange(-L, L + 1), "gain": gain}
