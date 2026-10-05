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
from ..precond import direct, nearoffset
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
        nfull = res.full.shape[1]
        w.save_array("pre", res.full, {"axes": ["shot", "offset_index", "time"],
                                       "offsets": res.offsets.tolist(), "dt": g.dt, "t0": g.t0,
                                       "direct_wave": pc.direct.method})
        w.save_array("trace_flags", res.flags,
                     {"axes": ["shot", "offset_index"],
                      "legend": {"0": "missing", "1": "measured", "2": "reconstructed_cmp",
                                 "3": "reconstructed_shot"}})

        # ---- 3. reciprocity + data matrix --------------------------------------
        dmc = pc.datamatrix
        src, flags = dm.build_index(shot_grid, g.ngrid, res.flags, g.cable_side,
                                    reciprocity=dmc.reciprocity)
        qc["coverage"] = dm.coverage(flags, shot_grid)
        log.kv(logger, "data-matrix coverage (shot nodes)", **qc["coverage"]["shot_nodes"])
        w.save_array("dm_source", src, {"axes": ["grid_node", "shot"],
                                        "index": "shot * nfull + offset_index", "nfull": nfull})
        w.save_array("dm_flags", flags, {"axes": ["grid_node", "shot"],
                                         "legend": {str(k): v for k, v in dm.FLAG_NAMES.items()}})

        nfft = spectral.nfft_for(g.ns, dmc.pad_factor)
        bins, freqs = spectral.freq_bins(nfft, g.dt, dmc.fmin, dmc.fmax)
        spectra = np.empty((g.nshot, nfull, len(bins)), dtype=np.complex64)
        for s0 in range(0, g.nshot, 50):
            spectra[s0:s0 + 50] = spectral.to_freq(res.full[s0:s0 + 50], nfft, bins, g.t0, g.dt)
        del res
        P = w.create_array("P_f", (len(bins), g.ngrid, g.nshot), np.complex64,
                           {"axes": ["freq", "grid_node", "shot"]})
        dm.assemble(P, spectra, src, dmc.freq_block)
        P.flush()
        del P, spectra
        w.save_json("datamatrix.json", {
            "nfft": nfft, "dt": g.dt, "ns": g.ns, "t0": g.t0, "pad_factor": dmc.pad_factor,
            "freq_bins": bins.tolist(), "freqs": freqs.tolist(), "df": 1.0 / (nfft * g.dt),
            "grid_origin": g.grid_origin, "dx": g.dx, "ngrid": g.ngrid,
            "shot_grid": shot_grid.tolist(), "nfull": nfull, "cable_side": g.cable_side,
            "reciprocity": dmc.reciprocity,
            "convention": "P(f) = sum_t p(t) exp(-i 2 pi f t), rows receivers, columns shots",
        })
        log.kv(logger, "data matrix", nfreq=len(bins), ngrid=g.ngrid, nshot=g.nshot,
               nfft=nfft, fmax=float(freqs[-1]))
        w.save_json("precondition_qc.json", qc)


def _no_reconstruction(cube, present, g):
    j0 = int(round(g.offsets[0] / g.dx))
    nshot, nchan, nt = cube.shape
    full = np.zeros((nshot, j0 + nchan, nt), np.float32)
    full[:, j0:] = cube
    flags = np.zeros((nshot, j0 + nchan), np.int8)
    flags[:, j0:] = np.where(present, nearoffset.MEASURED, nearoffset.MISSING)
    return full, flags, g.dx * np.arange(j0 + nchan), {"targets": nshot * j0}
