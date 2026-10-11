"""L2 (and hybrid L1) matching-filter steps.

``l2_local``: one short non-causal filter per regressor and per sliding
(trace x time) window, fitted jointly, blended with partition-of-unity tapers
(:mod:`srme.adapt.matching`; numerically identical to the former adapt passes).
Optional safeguards: ``gain_clip`` brings each window's gain
rms(matched) / rms(first regressor) into [lo, hi]; ``smooth`` averages the filter
coefficients over [nx, nt] neighbouring windows.

``l2_global``: one filter per regressor for the whole gather (uniform weights). It
equals ``l2_local`` with one window covering the gather, ``taper: none`` and
``damping_floor: 0`` (invariance test).

Both accept ``mu_rel``: a ridge toward the identity filter (the incoming model
unchanged), mu = mu_rel x the data energy of the window (see matching.py).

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

from ...units import unit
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
    """Syntax only: each regressor is SOURCE[:hilbert] with a non-empty SOURCE, read
    from ``ctx.aux[SOURCE]`` unless it is ``model``; which sources exist is the
    caller's business (the SRME config checks stage names)."""
    if not p.regressors:
        raise ValueError("regressors must not be empty")
    for r in p.regressors:
        src, _, tr = r.partition(":")
        if tr not in ("", "hilbert"):
            raise ValueError(f"unknown transform '{tr}' in regressor '{r}'")
        if not src:
            raise ValueError(f"regressor '{r}': empty source")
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
    filter_len: float = unit("s", 0.06)  # s
    win_t: float = unit("s", 0.5)    # s
    win_x: int = unit("traces", 32)  # traces
    overlap_t: float = unit(None, 0.5)
    overlap_x: float = unit(None, 0.5)
    damping: float = unit(None, 1e-3)
    damping_floor: float = unit(None, 1e-3)
    l1_iters: int = unit(None, 10)
    l1_eps: float = unit(None, 0.03)
    # per-window caps (filters scaled down): rms(matched) <= max_gain * rms(regressor),
    # rms(matched) <= max_energy_ratio * rms(data); None = off
    max_gain: float | None = unit(None, None)
    max_energy_ratio: float | None = unit(None, None)
    gain_mode: str = "total"         # total | each (per regressor)
    extra_damping: float = unit(None, 1.0)  # damping multiplier for regressors after the first
    gain_clip: list[float] | None = unit(None, None)  # [lo, hi] window gain range (two-sided); None = off
    smooth: list[int] | None = unit(None, None)  # [nx, nt] windows to average filters over; None = off
    taper: str = "hann"              # estimation weights: hann | none (uniform on the window)
    mu_rel: float = unit(None, 0.0)  # ridge toward identity, relative to the window data energy
    # minimum ratio of independent samples (2 x bandwidth x effective window length x
    # effective traces) to free parameters (regressors x taps); sets win_t; None = win_t
    min_dof_ratio: float | None = unit(None, None)
    bandwidth_hz: float | None = unit("Hz", None)  # for min_dof_ratio; None = equivalent bandwidth of D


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
    if p.taper not in ("hann", "none"):
        raise ValueError("taper must be hann|none")
    if p.mu_rel < 0:
        raise ValueError("mu_rel must be >= 0")
    if p.min_dof_ratio is not None and p.min_dof_ratio <= 0:
        raise ValueError("min_dof_ratio must be > 0")
    if p.bandwidth_hz is not None and p.bandwidth_hz <= 0:
        raise ValueError("bandwidth_hz must be > 0")


def equivalent_bandwidth(d: np.ndarray, dt: float) -> float:
    """(sum P)^2 / sum P^2 x df of the average power spectrum: the bandwidth of a flat
    spectrum with the same number of independent samples per unit time."""
    P = np.mean(np.abs(np.fft.rfft(np.asarray(d, np.float64), axis=-1)) ** 2, axis=0)
    df = 1.0 / (np.shape(d)[-1] * dt)
    return float(P.sum() ** 2 / max(np.sum(P * P), 1e-300) * df)


def _eff(n: int, taper: str) -> float:
    if taper == "none":
        return float(n)
    w = np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2          # the window bump of patches.py
    return float(w.sum() ** 2 / np.sum(w * w))


def l2_dof(D, p, mp, nreg: int, dt: float) -> tuple[int, float, float]:
    """(win_t samples, achieved ratio, bandwidth) for the local filters."""
    ntr, nt = np.shape(D)
    B = p.bandwidth_hz or equivalent_bandwidth(D, dt)
    nparam = nreg * (2 * mp.half_len + 1)
    nx_eff = min(_eff(min(mp.win_x, ntr), p.taper), ntr)
    win_t = mp.win_t
    if p.min_dof_ratio is not None:
        need = p.min_dof_ratio * nparam / (2 * B * nx_eff * dt)            # effective samples
        win_t = int(np.ceil(need * 101 / _eff(101, p.taper)))
    win_t = int(min(max(win_t, 2), nt))
    ratio = 2 * B * min(_eff(win_t, p.taper), nt) * dt * nx_eff / nparam
    return win_t, float(ratio), float(B)


def matching_params(p: LocalParams, dt: float) -> matching.Params:
    return matching.Params(half_len=max(1, int(round(p.filter_len / 2 / dt))),
                           win_t=max(2, int(round(p.win_t / dt))), win_x=p.win_x,
                           overlap_t=p.overlap_t, overlap_x=p.overlap_x, damping=p.damping,
                           damping_floor=p.damping_floor, norm=p.method,
                           l1_iters=p.l1_iters, l1_eps=p.l1_eps, max_gain=p.max_gain,
                           max_energy_ratio=p.max_energy_ratio, gain_mode=p.gain_mode,
                           extra_damping=p.extra_damping, taper=p.taper, mu_rel=p.mu_rel)


@register("l2_local", LocalParams, aux=aux_names, check=_check_local)
def l2_local(D, M, ctx, p: LocalParams):
    """Local least-squares matching filters on sliding (trace x time) windows, blended with
    partition-of-unity tapers (optionally hybrid L1 by IRLS)."""
    mp = matching_params(p, ctx.dt)
    ntr, nt = D.shape
    mp.win_t, dof, bw = l2_dof(D, p, mp, len(p.regressors), ctx.dt)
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
            "windows_capped_energy": st.get("capped_energy", 0),
            "win_t_s": mp.win_t * ctx.dt, "dof_ratio": dof, "bandwidth_hz": bw}
    if p.min_dof_ratio is not None:
        diag["dof_capped"] = dof < 0.999 * p.min_dof_ratio
    if "gain_before_clip" in st:
        diag["gain_before_clip"] = st["gain_before_clip"].astype(np.float32)
    return _finish(D, M, m, p), diag


# ------------------------------------------------------------------ l2_global
@dataclass
class GlobalParams:
    regressors: list[str] = field(default_factory=lambda: ["model"])
    target: str = "data"
    filter_len: float = unit("s", 0.06)  # s
    damping: float = unit(None, 1e-3)  # relative to the mean diagonal of the normal matrix
    extra_damping: float = unit(None, 1.0)
    mu_rel: float = unit(None, 0.0)  # ridge toward identity, relative to the gather data energy


@register("l2_global", GlobalParams, aux=aux_names, check=_check_common)
def l2_global(D, M, ctx, p: GlobalParams):
    """One least-squares matching filter per regressor for the whole gather."""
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
        mu = p.mu_rel * float(np.sum(tgt * tgt))
        delta = np.zeros(len(eye))
        delta[L] = 1.0                           # identity on the first regressor (sliding order)
        coef = np.linalg.solve(R + p.damping * dg * eye + mu * np.eye(len(eye)), c + mu * delta)
        m = np.einsum("xtk,k->xt", X, coef)
        filt = matching.to_lags(coef.reshape(len(regs), nk))
    e0 = float(np.sum(np.square(regs[0], dtype=np.float64)))
    gain = float(np.sqrt(np.sum(m * m) / e0)) if e0 > 0 else 0.0
    return _finish(D, M, m, p), {"filters": filt.astype(np.float32),
                                 "lags": np.arange(-L, L + 1), "gain": gain}


# ------------------------------------------------------------------ l1_match
@dataclass
class L1Params:
    """Hybrid L1/L2 matching by IRLS (Guitton & Verschuur 2004), global or local.
    ``scope: global`` is one filter for the whole gather with uniform weights (equal
    to ``scope: local`` with one window covering the gather and ``taper: none``)."""
    scope: str = "global"            # global | local
    regressors: list[str] = field(default_factory=lambda: ["model"])
    target: str = "data"
    filter_len: float = unit("s", 0.06)  # s
    win_t: float = unit("s", 0.5)    # s (local)
    win_x: int = unit("traces", 32)  # traces (local)
    overlap_t: float = unit(None, 0.5)
    overlap_x: float = unit(None, 0.5)
    damping: float = unit(None, 1e-3)
    damping_floor: float = unit(None, 1e-3)  # local only (a global fit has no other windows)
    l1_iters: int = unit(None, 10)
    l1_eps: float = unit(None, 0.03)  # hybrid threshold, relative to rms(w d) in the window
    taper: str = "hann"              # local estimation weights: hann | none
    mu_rel: float = unit(None, 0.0)  # ridge toward identity, relative to window data energy
    max_gain: float | None = unit(None, None)  # per-window cap rms(matched) <= max_gain rms(model)
    extra_damping: float = unit(None, 1.0)


def _check_l1(p: L1Params) -> None:
    _check_common(p)
    if p.scope not in ("global", "local"):
        raise ValueError("scope must be global|local")
    if p.l1_iters < 1 or p.l1_eps <= 0:
        raise ValueError("l1_iters >= 1 and l1_eps > 0 required")
    if p.taper not in ("hann", "none"):
        raise ValueError("taper must be hann|none")
    if p.mu_rel < 0:
        raise ValueError("mu_rel must be >= 0")
    if p.max_gain is not None and p.max_gain <= 0:
        raise ValueError("max_gain must be > 0")


@register("l1_match", L1Params, aux=aux_names, check=_check_l1)
def l1_match(D, M, ctx, p: L1Params):
    """Hybrid L1/L2 matching filters by IRLS (Guitton & Verschuur 2004), one for the gather
    or local windows."""
    ntr, nt = D.shape
    glob = p.scope == "global"
    lp = LocalParams(method="l1", regressors=p.regressors, target=p.target,
                     filter_len=p.filter_len,
                     win_t=(nt + 1) * ctx.dt if glob else p.win_t, win_x=ntr if glob else p.win_x,
                     overlap_t=p.overlap_t, overlap_x=p.overlap_x, damping=p.damping,
                     damping_floor=0.0 if glob else p.damping_floor, l1_iters=p.l1_iters,
                     l1_eps=p.l1_eps, max_gain=p.max_gain, extra_damping=p.extra_damping,
                     taper="none" if glob else p.taper, mu_rel=p.mu_rel)
    return l2_local(D, M, ctx, lp)
