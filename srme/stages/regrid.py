"""Step ``regrid`` — interpolate shots and receivers to dx/2 (see srme.precond.regrid).

Input: a gather set at the acquisition grid (``nearoffset``). Output: a gather set at
dx/2 (``orig_shot_index`` / ``offset_step`` map back to the acquisition traces),
regrid_qc.json (hold-out errors), optional gathers.su for inspection.
"""

from __future__ import annotations

import numpy as np

from .. import config as cfgmod
from .. import log
from ..io import su
from ..precond import regrid as rgmod
from ..store import StageReader, StageWriter
from .common import load_gather_set, out_name, save_gather_set

STEP = "regrid"


def params(cfg: cfgmod.Config) -> rgmod.Params:
    c, n = cfg.regrid, cfg.nearoffset
    return rgmod.Params(
        velocity=cfg.nmo_velocity(), fmax=c.fmax, damping=c.damping, iters=c.sparse_iters,
        upsample=n.upsample, par_window=c.par_window, q_min=n.q_min, q_max=n.q_max,
        lin_window=c.lin_window, lin_twindow=c.lin_twindow,
        p_max=c.p_max if c.p_max is not None else 1.05 / cfg.dataset.water_velocity,
        split=list(c.split), holdout_every=c.holdout_every)


def run(cfg: cfgmod.Config, force: bool = False, allow_stale: bool = False,
        variant: str | None = None) -> None:
    logger = log.get(STEP)
    c = cfg.regrid
    up = StageReader(cfg, c.input, allow_stale=allow_stale)
    with StageWriter(cfg, out_name(STEP, variant), force=force) as w:
        w.add_upstream(up)
        full, flags, grid = load_gather_set(up)
        if grid["offset_step"] != 1:
            raise ValueError(f"'{c.input}' is already regridded")
        sg = np.asarray(grid["shot_grid"])
        if np.any(np.diff(sg) != 1):
            raise ValueError("regrid needs contiguous shots every grid step "
                             "(missing shots, or shot step != receiver step)")
        prm = params(cfg)
        fine, fflags, stats = rgmod.regrid(np.asarray(full), flags, grid["dx"], grid["dt"], prm,
                                           grid["cable_side"], log=logger.info,
                                           workers=c.workers)
        log.kv(logger, "regrid", shape=list(fine.shape),
               holdout_offset_median=stats["holdout_offset"]["median"],
               holdout_midpoint_median=stats["holdout_midpoint"]["median"])
        dxf = grid["dx"] / 2
        fgrid = {**grid, "dx": dxf, "ngrid": 2 * grid["ngrid"] - 1,
                 "shot_grid": (2 * sg[0] + np.arange(fine.shape[0])).tolist(),
                 "orig_shot_index": (2 * np.asarray(grid["orig_shot_index"])).tolist(),
                 "offset_step": 2, "nfull_orig": grid["nfull_orig"],
                 "offsets": (dxf * np.arange(fine.shape[1])).tolist()}
        save_gather_set(w, fine, fflags, fgrid,
                        {str(k): v for k, v in rgmod.FLAG_NAMES.items()})
        w.save_json("regrid_qc.json", {"params": prm.__dict__, **stats})
        if c.write_su:
            write_gathers_su(w.path("gathers.su"), fine, fgrid)


def write_gathers_su(path, cube: np.ndarray, grid: dict) -> None:
    """Gather set as SU with rebuilt headers: fldr = shot number, tracf = offset index + 1,
    sx/gx in decimetres (scalco = -10) so half-metre positions are exact; offset in m
    (rounded: SEG-Y offset has no scaler)."""
    ns, no, nt = cube.shape
    h = su.empty_headers(ns * no)
    i = np.repeat(np.arange(ns), no)
    o = np.tile(np.arange(no), ns)
    sx = grid["grid_origin"] + grid["dx"] * np.asarray(grid["shot_grid"])[i]
    off = grid["dx"] * o
    gx = sx + grid["cable_side"] * off
    h["tracl"] = np.arange(1, len(h) + 1)
    h["fldr"] = i + 1
    h["tracf"] = o + 1
    h["offset"] = np.rint(off).astype(np.int32)
    h["scalco"] = -10
    h["sx"] = np.rint(sx * 10).astype(np.int32)
    h["gx"] = np.rint(gx * 10).astype(np.int32)
    h["cdp"] = np.rint((sx + gx) / grid["dx"]).astype(np.int32)
    h["ns"] = nt
    h["dt"] = int(round(grid["dt"] * 1e6))
    h["trid"] = 1
    bo = "<" if np.little_endian else ">"
    su.write_su(path, su.encode_headers(h, bo), cube.reshape(-1, nt), byteorder=bo)
