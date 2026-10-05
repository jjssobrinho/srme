"""Near-offset reconstruction (0 .. min measured offset - dx) by NMO + parabolic Radon.

Full offset axis: ``h_j = j * dx``, j = 0 .. nfull-1; measured channels occupy
j >= j0 = offset_min / dx. Targets are all (shot, j < j0).

CMP domain (default). With source and receiver steps equal to dx, the
midpoint of (shot grid index g, offset index j) in half-grid units is
``key = 2 g + cable_side * j`` (receivers behind the source, cable_side = -1:
midpoint x_s - h/2, key = 2 g - j). A CMP holds
offsets of one parity only (50 m steps for dx = 25 m). Each CMP that contains
targets is fitted with its measured traces up to ``fit_offset_max``. Targets
whose CMP has fewer than ``min_fold`` such traces (the last shots of the line,
where the CMP's measured traces would need shots beyond the line end) fall
back to the shot domain (the target's own shot gather), and are flagged.

Flags (``trace_flags[shot, j]``): 0 missing, 1 measured, 2 reconstructed in
CMP domain, 3 reconstructed in shot domain (fallback).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import nmo, radon

MISSING, MEASURED, REC_CMP, REC_SHOT = 0, 1, 2, 3


@dataclass
class Params:
    velocity: list
    fit_offset_max: float = 1000.0
    min_fold: int = 8
    q_min: float = -0.4
    q_max: float = 0.05
    nq: int | None = None
    fmax: float = 70.0
    damping: float = 1e-3
    sparse_iters: int = 3
    max_stretch: float = 1.0
    upsample: int = 4
    domain: str = "cmp"

    @classmethod
    def from_cfg(cls, c) -> "Params":
        return cls(velocity=c.velocity, fit_offset_max=c.fit_offset_max, min_fold=c.min_fold,
                   q_min=c.q_min, q_max=c.q_max, nq=c.nq, fmax=c.fmax, damping=c.damping,
                   sparse_iters=c.sparse_iters, max_stretch=c.max_stretch,
                   upsample=c.upsample, domain=c.domain)


@dataclass
class Result:
    full: np.ndarray                  # float32 [nshot, nfull, nt]
    flags: np.ndarray                 # int8 [nshot, nfull]
    offsets: np.ndarray               # [nfull]
    stats: dict = field(default_factory=dict)


def _fit_and_predict(gather: np.ndarray, h_fit, h_out, dt, p: Params, q, cache):
    c = nmo.nmo(gather, h_fit, dt, p.velocity, upsample=p.upsample, max_stretch=p.max_stretch)
    pc, misfit = radon.interpolate(c, np.asarray(h_fit, float), np.asarray(h_out, float), dt, q,
                                   p.fit_offset_max, p.fmax, p.damping, p.sparse_iters, cache)
    return nmo.inverse_nmo(pc, h_out, dt, p.velocity, upsample=p.upsample), misfit


def reconstruct(cube: np.ndarray, present: np.ndarray, shot_grid: np.ndarray,
                offsets: np.ndarray, dx: float, dt: float, p: Params,
                cable_side: int = -1, holdout_every: int = 0, log=None) -> Result:
    """``cube`` [nshot, nchan, nt] at ``offsets`` (regular, step dx, starting at j0*dx);
    ``present`` [nshot, nchan] bool; ``shot_grid`` grid index of each shot."""
    nshot, nchan, nt = cube.shape
    j0 = int(round(offsets[0] / dx))
    if abs(offsets[0] - j0 * dx) > 1e-6 * dx:
        raise ValueError("minimum offset is not a multiple of the grid step")
    nfull = j0 + nchan
    full = np.zeros((nshot, nfull, nt), dtype=np.float32)
    full[:, j0:] = cube
    flags = np.zeros((nshot, nfull), dtype=np.int8)
    flags[:, j0:] = np.where(present, MEASURED, MISSING)
    hfull = dx * np.arange(nfull)
    stats = {"targets": int(nshot * j0), "cmp_gathers": 0, "shot_fallback_gathers": 0,
             "misfit": [], "holdout": []}
    if j0 == 0:
        return Result(full, flags, hfull, stats)

    q = radon.q_axis(p.q_min, p.q_max, p.fmax, p.nq)
    jmax = min(nfull - 1, int(np.floor(p.fit_offset_max / dx + 1e-9)))
    if jmax - j0 + 1 < 3:
        raise ValueError("fit_offset_max leaves fewer than 3 measured offsets")
    shot_of_grid = {int(g): i for i, g in enumerate(shot_grid)}
    cache: dict = {}
    s = -cable_side            # midpoint key = 2 g - s * j  (s = +1 for receivers behind)

    def cmp_members(key):
        """Measured, present traces (ishot, j) in CMP ``key`` with j0 <= j <= jmax."""
        out = []
        for j in range(j0, jmax + 1):
            if (key + s * j) % 2:
                continue
            g = (key + s * j) // 2
            i = shot_of_grid.get(g)
            if i is not None and present[i, j - j0]:
                out.append((i, j))
        return out

    fallback: dict[int, list[int]] = {}
    if p.domain == "cmp":
        targets_by_key: dict[int, list[tuple[int, int]]] = {}
        for i, g in enumerate(shot_grid):
            for j in range(j0):
                targets_by_key.setdefault(2 * int(g) - s * j, []).append((i, j))
        keys = sorted(targets_by_key)
        for n, key in enumerate(keys):
            members = cmp_members(key)
            tg = targets_by_key[key]
            if len(members) < p.min_fold:
                for i, j in tg:
                    fallback.setdefault(i, []).append(j)
                continue
            gather = np.stack([cube[i, j - j0] for i, j in members])
            h_fit = hfull[[j for _, j in members]]
            pred, mis = _fit_and_predict(gather, h_fit, hfull[[j for _, j in tg]], dt, p, q, cache)
            for (i, j), tr in zip(tg, pred):
                full[i, j] = tr
                flags[i, j] = REC_CMP
            stats["cmp_gathers"] += 1
            stats["misfit"].append(mis)
            if holdout_every and n % holdout_every == 0:
                ho = _holdout(gather, h_fit, dt, p, q, cache, n_out=j0 // 2 or 1)
                if ho is not None:
                    stats["holdout"].append(ho)
            if log and n % 100 == 0:
                log(f"CMP {n + 1}/{len(keys)} fold={len(members)} misfit={mis:.3f}")
    else:
        fallback = {i: list(range(j0)) for i in range(nshot)}

    for i, js in sorted(fallback.items()):
        sel = np.flatnonzero(present[i, : jmax - j0 + 1])
        if len(sel) < 3:
            continue                                    # left as zeros, flag MISSING
        gather = cube[i, sel]
        pred, mis = _fit_and_predict(gather, offsets[sel], hfull[js], dt, p, q, cache)
        full[i, js] = pred
        flags[i, js] = REC_SHOT
        stats["shot_fallback_gathers"] += 1
        stats["misfit"].append(mis)

    m = np.asarray(stats["misfit"]) if stats["misfit"] else np.zeros(1)
    h = np.asarray(stats["holdout"]) if stats["holdout"] else np.full(1, np.nan)
    stats.update({
        "q_axis": [float(q[0]), float(q[-1]), int(len(q))],
        "fit_offsets_m": [float(j0 * dx), float(jmax * dx)],
        "misfit_median": float(np.median(m)), "misfit_p90": float(np.percentile(m, 90)),
        "holdout_n": int(len(stats["holdout"])),
        "holdout_err_median": float(np.nanmedian(h)) if np.isfinite(h).any() else None,
        "holdout_err_p90": float(np.nanpercentile(h, 90)) if np.isfinite(h).any() else None,
        "reconstructed_cmp": int((flags == REC_CMP).sum()),
        "reconstructed_shot": int((flags == REC_SHOT).sum()),
        "unreconstructed": int((flags[:, :j0] == MISSING).sum()),
    })
    del stats["misfit"], stats["holdout"]
    return Result(full, flags, hfull, stats)


def _holdout(gather, h_fit, dt, p: Params, q, cache, n_out: int) -> float | None:
    """Drop the ``n_out`` nearest measured traces, refit, return relative error on them.
    This mimics the real extrapolation distance and estimates reconstruction error
    on the actual data."""
    order = np.argsort(h_fit)
    out, keep = order[:n_out], order[n_out:]
    if len(keep) < p.min_fold // 2 or len(keep) < 3:
        return None
    pred, _ = _fit_and_predict(gather[keep], h_fit[keep], h_fit[out], dt, p, q, cache)
    ref = gather[out]
    den = np.linalg.norm(ref)
    return float(np.linalg.norm(pred - ref) / den) if den > 0 else None
