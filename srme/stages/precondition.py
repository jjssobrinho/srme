"""Stage 2 — precondition: direct-wave removal, near-offset reconstruction,
reciprocity and frequency-domain data-matrix assembly (fs only; gh/mult are
references and stay untouched in ingest).

Inputs: ``<run>/ingest/`` (fs.npy, trace_map.npy, geometry.json, shotwat.npy).

Outputs (``<run>/precondition/``):

* ``pre.npy``         float32 [shot, j, time], full offsets h_j = j dx (0 .. max),
                      direct wave removed; measured traces untouched otherwise.
* ``trace_flags.npy`` int8 [shot, j]: 0 missing, 1 measured, 2 reconstructed (CMP),
                      3 reconstructed (shot-domain fallback).
* ``P_f.npy``         complex64 [freq, grid node r, shot s]: data matrix P(x_r, x_s, f).
* ``dm_source.npy``   int64 [r, s] flat index ``shot * nfull + j`` into pre (-1 none).
* ``dm_flags.npy``    int8 [r, s] (see srme.precond.datamatrix.FLAG_NAMES).
* ``datamatrix.json`` nfft, dt, frequencies, grid, shot nodes, flag legend.
* ``precondition_qc.json`` direct-wave check, Radon fit/hold-out errors, coverage.
"""

from __future__ import annotations

import numpy as np

from .. import config as cfgmod
from .. import geometry as geo
from .. import log, spectral
from ..precond import datamatrix as dm
from ..precond import direct, nearoffset, regrid
from ..store import StageReader, StageWriter

STAGE = "precondition"


def _direct_wave_qc(before, after, offsets, dt, v=1500.0, max_offset=1000.0) -> dict:
    """rms after/before in a window around the direct arrival [h/v - 0.05, h/v + 0.1] s,
    near offsets only (where the window ends before the water-bottom reflection)."""
    nt = before.shape[-1]
    t = dt * np.arange(nt)
    sel = np.flatnonzero(np.abs(offsets) <= max_offset)
    if sel.size == 0:
        return {"checked_channels": 0}
    ta = np.abs(offsets[sel]) / v
    win = (t[None, :] >= ta[:, None] - 0.05) & (t[None, :] <= ta[:, None] + 0.10)
    b = before[:, sel][:, win]
    a = after[:, sel][:, win]
    rb = float(np.sqrt(np.mean(np.square(b, dtype=np.float64))))
    ra = float(np.sqrt(np.mean(np.square(a, dtype=np.float64))))
    return {"checked_channels": int(sel.size), "window": "h/1500 - 0.05 .. h/1500 + 0.10 s",
            "rms_before": rb, "rms_after": ra,
            "ratio_db": float(20 * np.log10(ra / rb)) if rb > 0 and ra > 0 else None}


def run(cfg: cfgmod.Config, force: bool = False, allow_stale: bool = False) -> None:
    logger = log.get(STAGE)
    pc = cfg.precondition
    up = StageReader(cfg, "ingest", allow_stale=allow_stale)
    with StageWriter(cfg, STAGE, force=force) as w:
        w.add_upstream(up)
        g = geo.Geometry.from_dict(up.json("geometry.json"))
        fs = np.array(up.array("fs"))
        present = np.asarray(up.array("trace_map")) >= 0
        qc: dict = {}

        # ---- 1. direct wave ------------------------------------------------
        if pc.direct.method == "exact":
            shotwat = np.asarray(up.array("shotwat"))
            pre_dw = direct.remove_exact(fs, shotwat, pc.direct.scale)
        elif pc.direct.method == "mute":
            pre_dw = direct.remove_mute(fs, g.offsets, g.dt, pc.direct.mute_velocity,
                                        pc.direct.mute_shift, pc.direct.mute_taper, g.t0)
        else:
            pre_dw = fs
        pre_dw[~present] = 0.0
        qc["direct"] = {"method": pc.direct.method,
                        **_direct_wave_qc(fs, pre_dw, g.offsets, g.dt)}
        log.kv(logger, "direct wave", **qc["direct"])
        del fs

        # ---- 2. near offsets -------------------------------------------------
        shot_grid = g.grid_index(g.shot_x)
        no = pc.nearoffset
        if no.method == "parabolic_radon":
            res = nearoffset.reconstruct(
                pre_dw, present, shot_grid, g.offsets, g.dx, g.dt,
                nearoffset.Params.from_cfg(no), cable_side=g.cable_side,
                holdout_every=no.holdout_every if no.holdout_qc else 0,
                log=lambda m: logger.info(m))
        else:
            res = nearoffset.Result(*_no_reconstruction(pre_dw, present, g))
        qc["nearoffset"] = {"method": no.method, **res.stats}
        log.kv(logger, "near offsets", **{k: v for k, v in res.stats.items()
                                          if not isinstance(v, list)})
        del pre_dw
        nfull = res_nfull = res.full.shape[1]
        w.save_array("pre", res.full, {"axes": ["shot", "offset_index", "time"],
                                       "offsets": res.offsets.tolist(), "dt": g.dt, "t0": g.t0,
                                       "direct_wave": pc.direct.method})
        w.save_array("trace_flags", res.flags,
                     {"axes": ["shot", "offset_index"],
                      "legend": {"0": "missing", "1": "measured", "2": "reconstructed_cmp",
                                 "3": "reconstructed_shot"}})

        # ---- 3. optional regridding to dx/2 ------------------------------------------
        rg = pc.regrid
        dm_grid = {"dx": g.dx, "ngrid": g.ngrid, "shot_grid": shot_grid,
                   "orig_shot_index": np.arange(g.nshot), "offset_step": 1}
        cube, cube_flags = res.full, res.flags
        if rg.factor == 2:
            if np.any(np.diff(shot_grid) != 1):
                raise ValueError("regrid needs contiguous shots every grid step "
                                 "(missing shots or a shot step != receiver step)")
            prm = regrid.Params(
                velocity=no.velocity, fmax=rg.fmax, damping=rg.damping, iters=rg.sparse_iters,
                upsample=no.upsample, par_window=rg.par_window, q_min=no.q_min, q_max=no.q_max,
                lin_window=rg.lin_window, lin_twindow=rg.lin_twindow, p_max=rg.p_max,
                split=list(rg.split), holdout_every=rg.holdout_every)
            cube, cube_flags, rstats = regrid.regrid(res.full, res.flags, g.dx, g.dt, prm,
                                                     g.cable_side, log=logger.info,
                                                     workers=rg.workers)
            qc["regrid"] = rstats
            log.kv(logger, "regrid to dx/2", shape=list(cube.shape),
                   holdout_offset_median=rstats["holdout_offset"]["median"],
                   holdout_midpoint_median=rstats["holdout_midpoint"]["median"])
            dm_grid = {"dx": g.dx / 2, "ngrid": 2 * g.ngrid - 1,
                       "shot_grid": 2 * shot_grid[0] + np.arange(cube.shape[0]),
                       "orig_shot_index": 2 * np.arange(g.nshot), "offset_step": 2}
            w.save_array("pre_fine", cube, {"axes": ["fine_shot", "fine_offset_index", "time"],
                                            "dx": g.dx / 2, "dt": g.dt, "t0": g.t0,
                                            "offsets": (g.dx / 2 * np.arange(cube.shape[1])).tolist(),
                                            "shot_x": (g.grid_origin + g.dx / 2 *
                                                       dm_grid["shot_grid"]).tolist()})
            w.save_array("trace_flags_fine", cube_flags,
                         {"axes": ["fine_shot", "fine_offset_index"],
                          "legend": {str(k): v for k, v in regrid.FLAG_NAMES.items()}})
            if rg.write_su:
                _write_fine_su(w, cube, g, dm_grid)

        # ---- 4. reciprocity + data matrix --------------------------------------
        dmc = pc.datamatrix
        shot_grid_dm = np.asarray(dm_grid["shot_grid"])
        nfull = cube.shape[1]
        src, flags = dm.build_index(shot_grid_dm, dm_grid["ngrid"], cube_flags, g.cable_side,
                                    reciprocity=dmc.reciprocity)
        qc["coverage"] = dm.coverage(flags, shot_grid_dm)
        log.kv(logger, "data-matrix coverage (shot nodes)", **qc["coverage"]["shot_nodes"])
        w.save_array("dm_source", src, {"axes": ["grid_node", "shot"],
                                        "index": "shot * nfull + offset_index", "nfull": nfull})
        w.save_array("dm_flags", flags, {"axes": ["grid_node", "shot"],
                                         "legend": {str(k): v for k, v in dm.FLAG_NAMES.items()}})

        nfft = spectral.nfft_for(g.ns, dmc.pad_factor)
        bins, freqs = spectral.freq_bins(nfft, g.dt, dmc.fmin, dmc.fmax)
        nsdm = cube.shape[0]
        spectra = np.empty((nsdm, nfull, len(bins)), dtype=np.complex64)
        for s0 in range(0, nsdm, 50):
            spectra[s0:s0 + 50] = spectral.to_freq(cube[s0:s0 + 50], nfft, bins, g.t0, g.dt)
        del res, cube
        P = w.create_array("P_f", (len(bins), dm_grid["ngrid"], nsdm), np.complex64,
                           {"axes": ["freq", "grid_node", "shot"]})
        dm.assemble(P, spectra, src, dmc.freq_block)
        P.flush()
        del P, spectra
        w.save_json("datamatrix.json", {
            "nfft": nfft, "dt": g.dt, "ns": g.ns, "t0": g.t0, "pad_factor": dmc.pad_factor,
            "freq_bins": bins.tolist(), "freqs": freqs.tolist(), "df": 1.0 / (nfft * g.dt),
            "grid_origin": g.grid_origin, "dx": dm_grid["dx"], "ngrid": dm_grid["ngrid"],
            "shot_grid": shot_grid_dm.tolist(), "nfull": nfull, "cable_side": g.cable_side,
            "reciprocity": dmc.reciprocity, "regrid_factor": rg.factor,
            "orig_shot_index": np.asarray(dm_grid["orig_shot_index"]).tolist(),
            "offset_step": dm_grid["offset_step"], "nfull_orig": res_nfull,
            "convention": "P(f) = sum_t p(t) exp(-i 2 pi f t), rows receivers, columns shots",
        })
        log.kv(logger, "data matrix", nfreq=len(bins), ngrid=dm_grid["ngrid"], nshot=nsdm,
               dx=dm_grid["dx"], nfft=nfft, fmax=float(freqs[-1]))
        w.save_json("precondition_qc.json", qc)


def _write_fine_su(w, cube, g, dm_grid) -> None:
    """Interpolated fine data as SU (headers rebuilt: fldr = fine shot number,
    tracf = fine offset index + 1, coordinates in m with scalco = 1)."""
    from ..io import su
    nsf, nof, nt = cube.shape
    h = su.empty_headers(nsf * nof)
    i = np.repeat(np.arange(nsf), nof)
    o = np.tile(np.arange(nof), nsf)
    sx = g.grid_origin + dm_grid["dx"] * np.asarray(dm_grid["shot_grid"])[i]
    off = dm_grid["dx"] * o
    gx = sx + g.cable_side * off
    h["tracl"] = np.arange(1, len(h) + 1)
    h["fldr"] = i + 1
    h["tracf"] = o + 1
    h["offset"] = np.rint(off).astype(np.int32)
    h["sx"] = np.rint(sx).astype(np.int32)
    h["gx"] = np.rint(gx).astype(np.int32)
    h["cdp"] = np.rint((sx + gx) / dm_grid["dx"]).astype(np.int32)
    h["scalco"] = 1
    h["ns"] = nt
    h["dt"] = int(round(g.dt * 1e6))
    h["trid"] = 1
    bo = "<" if np.little_endian else ">"
    su.write_su(w.path("pre_fine.su"), su.encode_headers(h, bo), cube.reshape(-1, nt),
                byteorder=bo)


def _no_reconstruction(cube, present, g):
    j0 = int(round(g.offsets[0] / g.dx))
    nshot, nchan, nt = cube.shape
    full = np.zeros((nshot, j0 + nchan, nt), np.float32)
    full[:, j0:] = cube
    flags = np.zeros((nshot, j0 + nchan), np.int8)
    flags[:, j0:] = np.where(present, nearoffset.MEASURED, nearoffset.MISSING)
    return full, flags, g.dx * np.arange(j0 + nchan), {"targets": nshot * j0}
