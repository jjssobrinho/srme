"""Stage 3 — predict: surface-related multiple prediction M = P A P (or iterative).

Inputs: ``precondition/`` (P_f, datamatrix.json, dm_source, trace_flags, pre),
``ingest/`` (geometry, shotwat, headers, and ``mult`` for the diagnostic only).

Outputs (``<run>/predict/``):

* ``pred.npy``        float32 [shot, channel, time]  prediction in the input geometry
                      (the 114 recorded channels) — input of ``adapt``.
* ``pred_full.npy``   float32 [shot, j, time]  same on the full offset axis 0..max.
* ``prediction.su``   ``pred`` with the original fs headers.
* ``p0.npy``          (iterative only) multiple-free estimate on the recorded channels.
* ``A.npy``           operator actually used, [freq] or [freq, kx]; ``operator.json``
                      (mode, calibration, inner grid, eps, band...).
* ``M_f.npy``         (save_matrix only) predicted data matrix [freq, grid, shot].
* ``prediction_qc.json``  calibration summary, convergence, and — when the
                      reference ``mult`` exists — a per-frequency least-squares fit
                      of the prediction to it (|a(f)| ~ const and phase ~ 0 mean the
                      operator is right up to what adaptive subtraction absorbs).
"""

from __future__ import annotations

import numpy as np

from .. import config as cfgmod
from .. import geometry as geo
from .. import log, spectral
from ..precond import datamatrix as dm
from ..predict import operator as op
from ..predict import srme
from ..store import StageReader, StageWriter
from ..wavelet import ricker_spectrum
from .common import time_window_weights, write_su_product

STAGE = "predict"


def build_operator(cfg: cfgmod.Config, g: geo.Geometry, dmeta: dict, inner: srme.Inner,
                   shotwat: np.ndarray | None) -> tuple[np.ndarray, dict]:
    pr = cfg.predict
    freqs = np.asarray(dmeta["freqs"])
    bins = np.asarray(dmeta["freq_bins"])
    nfft = dmeta["nfft"]
    info: dict = {"operator": pr.operator, "inner_dx": inner.dx, "inner_nodes": len(inner.nodes),
                  "inner_missing_shots": inner.missing, "band": pr.band,
                  "edge_taper_m": pr.edge_taper}
    if pr.operator == "scalar":
        # S * [2i sin(kz d)]^2 is real and negative for a zero-phase wavelet, so the
        # deterministic operator reduces to +dx * 2ik * (positive amplitude). Keeping
        # the 2D factor 2ik makes the prediction phase-correct; only the amplitude
        # spectrum is left to the adaptive subtraction. Without it the prediction is
        # rotated by 90 degrees.
        k = 2 * np.pi * freqs / cfg.predict.water_velocity
        num = 2j * k if pr.dipole else np.ones_like(k)
        A = inner.dx * pr.scalar_value * num * op.band_taper(freqs, pr.band)
        info.update({"scalar_value": pr.scalar_value, "dipole": pr.dipole})
        return _antialias(A.astype(np.complex128), freqs, inner, cfg, info), info

    depth = pr.ghost_depth if pr.ghost_depth is not None else g.src_depth
    c = pr.water_velocity
    info.update({"angles": pr.angles, "dipole": pr.dipole, "wavelet": pr.wavelet,
                 "ghost_depth": depth, "water_velocity": c, "eps": pr.eps})
    calib = None
    if shotwat is not None:
        direct = cfg.precondition.direct.scale * shotwat
        calib = op.calibrate_source(direct, g.offsets, g.dt, nfft, bins, depth, c,
                                    pr.ricker_f0, tuple(pr.calib_band), pr.calib_max_offset)
        info["calibration"] = {k: v for k, v in calib.items()
                               if k not in ("freqs", "S_est")}
        info["calibration"]["S_est_abs"] = np.abs(calib["S_est"]).tolist()
        info["calibration"]["S_est_phase"] = np.angle(calib["S_est"]).tolist()
    if pr.wavelet == "estimated":
        if calib is None:
            raise ValueError("predict.wavelet=estimated needs shotwat")
        S = calib["S_est"] * op.band_taper(freqs, [pr.calib_band[0] / 2, pr.calib_band[0],
                                                   pr.band[2], pr.band[3]]) + 0j
    else:
        if pr.source_scale is not None:
            s = pr.source_scale
        elif calib is not None:
            s = calib["ricker_scale"]
        else:
            raise ValueError("deterministic operator needs shotwat or predict.source_scale")
        info["source_scale_used"] = s
        S = s * ricker_spectrum(freqs, pr.ricker_f0) + 0j
    if pr.angles == "vertical":
        A = op.vertical_operator(freqs, S, depth, inner.dx, c, pr.eps, pr.band, pr.dipole)
    else:
        kx = op.kx_axis(len(inner.nodes), inner.dx, pr.kx_pad)
        A = op.kx_operator(freqs, kx, S, depth, inner.dx, c, pr.eps, pr.band, pr.dipole)
        info["nkx"] = len(kx)
    return _antialias(A, freqs, inner, cfg, info), info


def _antialias(A: np.ndarray, freqs, inner: srme.Inner, cfg: cfgmod.Config, info: dict):
    """Spatial anti-alias mask (turns a vertical/scalar A[f] into A[f, kx]). Returns the
    masked operator, or (masked, unmasked) when an offset blend is configured; the
    stage turns the pair into a srme.Blend once the grid is known."""
    pr = cfg.predict
    info["antialias"] = pr.antialias
    if not pr.antialias:
        return A
    kx = op.kx_axis(len(inner.nodes), inner.dx, pr.kx_pad)
    mask = op.antialias_mask(freqs, kx, inner.dx, pr.water_velocity, pr.antialias_taper)
    info.update({"nkx": len(kx), "antialias_taper": pr.antialias_taper,
                 "alias_free_below_hz": pr.water_velocity / (2 * inner.dx),
                 "antialias_offsets": pr.antialias_offsets})
    masked = (A[:, None] if A.ndim == 1 else A) * mask
    if pr.antialias_offsets is None:
        return masked
    return masked, A


def fit_to_reference(pred: np.ndarray, ref: np.ndarray, dt: float, tmin: float,
                     nfft: int, bins: np.ndarray, freqs: np.ndarray) -> dict:
    """Per-frequency complex LS scalar a(f) with ref ~ a(f) * pred, after a top mute
    at ``tmin``; plus global correlation and scalar in time."""
    w = time_window_weights(pred.shape[-1], dt, tmin)
    p = (pred * w).reshape(-1, pred.shape[-1])
    r = (ref * w).reshape(-1, ref.shape[-1])
    num = np.zeros(len(bins), complex)
    den = np.zeros(len(bins))
    rr = np.zeros(len(bins))
    for c0 in range(0, len(p), 2000):
        Pp = spectral.to_freq(p[c0:c0 + 2000], nfft, bins)
        Rr = spectral.to_freq(r[c0:c0 + 2000], nfft, bins)
        num += np.sum(np.conj(Pp) * Rr, axis=0)
        den += np.sum(np.abs(Pp) ** 2, axis=0)
        rr += np.sum(np.abs(Rr) ** 2, axis=0)
    a = np.where(den > 0, num / np.where(den > 0, den, 1), 0)
    coh = np.where(den * rr > 0, np.abs(num) / np.sqrt(np.maximum(den * rr, 1e-300)), 0)
    pv, rv = p.ravel().astype(np.float64), r.ravel().astype(np.float64)
    corr = float(pv @ rv / np.sqrt((pv @ pv) * (rv @ rv))) if pv.any() and rv.any() else None
    scal = float(pv @ rv / (pv @ pv)) if pv.any() else None
    step = max(1, len(freqs) // 60)
    return {"tmin": tmin, "time_corr": corr, "time_ls_scalar": scal,
            "freqs": freqs[::step].tolist(), "abs_a": np.abs(a)[::step].tolist(),
            "phase_a_deg": np.degrees(np.angle(a))[::step].tolist(),
            "coherence": coh[::step].tolist()}


def run(cfg: cfgmod.Config, force: bool = False, allow_stale: bool = False) -> None:
    logger = log.get(STAGE)
    pr = cfg.predict
    up_i = StageReader(cfg, "ingest", allow_stale=allow_stale)
    up_p = StageReader(cfg, "precondition", allow_stale=allow_stale)
    with StageWriter(cfg, STAGE, force=force) as w:
        w.add_upstream(up_i)
        w.add_upstream(up_p)
        g = geo.Geometry.from_dict(up_i.json("geometry.json"))
        dmeta = up_p.json("datamatrix.json")
        nfft, bins = dmeta["nfft"], np.asarray(dmeta["freq_bins"])
        freqs = np.asarray(dmeta["freqs"])
        shot_grid = np.asarray(dmeta["shot_grid"])
        dm_dx = dmeta.get("dx", g.dx)
        ngrid_dm = dmeta.get("ngrid", g.ngrid)
        # original (acquisition-grid) traces inside a possibly regridded data matrix
        orig_cols = np.asarray(dmeta.get("orig_shot_index", np.arange(len(shot_grid))))
        step = dmeta.get("offset_step", 1)
        nfull = dmeta.get("nfull_orig", dmeta["nfull"])
        j0 = nfull - g.nchan
        inner = srme.Inner.from_shots(shot_grid, dm_dx).with_edge_taper(pr.edge_taper)
        shotwat = np.asarray(up_i.array("shotwat")) if (up_i.path / "shotwat.npy").exists() else None
        A, info = build_operator(cfg, g, dmeta, inner, shotwat)
        if isinstance(A, tuple):
            h1, h2 = pr.antialias_offsets
            A = srme.Blend(A[0], A[1], srme.offset_weights(ngrid_dm, shot_grid, dm_dx, h1, h2))
            w.save_array("A_far", A.far.astype(np.complex64),
                         {"axes": ["freq"] if A.far.ndim == 1 else ["freq", "kx"],
                          "note": f"unmasked operator, used beyond {h2} m output offset"})
            A_main = A.near
        else:
            A_main = A
        w.save_array("A", A_main.astype(np.complex64),
                     {"axes": ["freq"] if A_main.ndim == 1 else ["freq", "kx"]})
        w.save_json("operator.json", info)
        if "calibration" in info:
            c = info["calibration"]
            log.kv(logger, "source calibration", ricker_scale=f"{c['ricker_scale']:.4g}",
                   delay_ms=round(1e3 * c["delay_s"], 2), misfit_ricker=round(c["misfit_ricker"], 3),
                   misfit_estimated=round(c["misfit_estimated"], 3))

        P_mm = up_p.array("P_f")
        nf = P_mm.shape[0]
        offs_j = np.arange(nfull)                       # original offset indices
        offs_dm = step * offs_j                         # same offsets on the data-matrix grid
        sg_orig = shot_grid[orig_cols]

        def extract(X):
            return np.moveaxis(dm.extract_gathers(X, sg_orig, offs_dm, g.cable_side,
                                                  columns=orig_cols), 0, -1)

        Mg = np.zeros((g.nshot, nfull, nf), dtype=np.complex64)
        qc: dict = {"operator": {k: v for k, v in info.items() if k != "calibration"}}
        if "calibration" in info:
            qc["calibration"] = {k: v for k, v in info["calibration"].items()
                                 if not k.startswith("S_est")}
        M_mm = (w.create_array("M_f", P_mm.shape, np.complex64, {"axes": ["freq", "grid_node", "shot"]})
                if pr.save_matrix else None)
        p0g = None
        if pr.iterations == 0:
            for f0 in range(0, nf, pr.freq_block):
                sl = slice(f0, f0 + pr.freq_block)
                Mb = srme.predict_block(np.asarray(P_mm[sl]), A[sl], inner)
                Mg[:, :, sl] = extract(Mb)
                if M_mm is not None:
                    M_mm[sl] = Mb
            log.kv(logger, "one-pass prediction done", nfreq=nf, inner=len(inner.nodes))
        else:
            src = np.asarray(up_p.array("dm_source"))
            P = np.asarray(P_mm)
            P0, hist = srme.iterate(
                P, A, inner, pr.iterations, mask=(src >= 0),
                window=lambda Z: srme.window_time(Z, nfft, bins, g.ns),
                freq_block=pr.freq_block, log=logger.info)
            M = P - P0
            Mg[:] = extract(M)
            p0g = extract(P0)
            if M_mm is not None:
                M_mm[:] = M
            qc["iterations"] = {"n": pr.iterations, "relative_update": hist}
            del P, P0, M
        if M_mm is not None:
            M_mm.flush()

        pred_full = spectral.to_time(Mg, nfft, g.ns, bins, g.t0, g.dt).astype(np.float32)
        del Mg
        meta = {"axes": ["shot", "channel", "time"], "dt": g.dt, "t0": g.t0}
        w.save_array("pred_full", pred_full, {**meta, "offsets": (g.dx * offs_j).tolist()})
        pred = np.ascontiguousarray(pred_full[:, j0:])
        w.save_array("pred", pred, {**meta, "offsets": g.offsets.tolist()})
        write_su_product(w, "prediction.su", pred, up_i)
        if p0g is not None:
            p0 = spectral.to_time(p0g, nfft, g.ns, bins, g.t0, g.dt).astype(np.float32)[:, j0:]
            w.save_array("p0", p0, {**meta, "offsets": g.offsets.tolist(),
                                    "note": "iterative SRME multiple-free estimate"})
        if (up_i.path / "mult.npy").exists():
            qc["fit_to_mult"] = fit_to_reference(pred, np.asarray(up_i.array("mult")), g.dt,
                                                 pr.diag_tmin, nfft, bins, freqs)
            f = qc["fit_to_mult"]
            log.kv(logger, "fit to reference mult (diagnostic)",
                   time_corr=round(f["time_corr"] or 0, 3),
                   time_ls_scalar=f"{f['time_ls_scalar']:.4g}" if f["time_ls_scalar"] else None)
        w.save_json("prediction_qc.json", qc)
