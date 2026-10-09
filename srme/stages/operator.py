"""Step ``operator`` — the surface-multiple operator A (see srme.predict.operator).

Inputs: ``datamatrix`` (frequency axis, surface grid); ``ingest`` (geometry, direct-wave
model, found upstream); the ``direct`` step named by ``operator.direct`` (fitted model
scale, when dataset.direct_model.scale_mode is fit).

Outputs: ``A.npy`` [freq] or [freq, kx]; with an anti-alias offset blend also
``A_far.npy`` (unmasked operator for far output offsets); ``operator.json``
(type, depths, wavelet, source calibration, anti-alias settings).
"""

from __future__ import annotations

import numpy as np

from .. import config as cfgmod
from .. import log
from ..predict import operator as op
from ..predict import srme
from ..store import StageReader, StageWriter, StageMissingError
from ..wavelet import ricker_spectrum
from .common import depths, find_upstream, geometry, out_name

STEP = "operator"


def inner_grid(dmeta: dict) -> srme.Inner:
    return srme.Inner.from_shots(np.asarray(dmeta["shot_grid"]), dmeta["dx"])


def model_scale(cfg: cfgmod.Config, direct: StageReader | None) -> float:
    """Data units per model unit: dataset scale, times the fitted factor if requested."""
    dm = cfg.dataset.direct_model
    if dm.scale_mode == "fit" and direct is not None:
        q = direct.json("direct_qc.json")
        return float(q.get("scale_used", dm.scale * q.get("fitted_factor", 1.0)))
    return dm.scale


def build(cfg: cfgmod.Config, dmeta: dict, g, model: np.ndarray | None, scale: float):
    """Returns (A, A_far or None, info)."""
    c = cfg.operator
    ds = cfg.dataset
    v = ds.water_velocity
    freqs = np.asarray(dmeta["freqs"])
    bins = np.asarray(dmeta["freq_bins"])
    inner = inner_grid(dmeta)
    info: dict = {"type": c.type, "inner_dx": inner.dx, "inner_nodes": len(inner.nodes),
                  "inner_missing_shots": inner.missing, "band": c.band,
                  "water_velocity": v}
    info["ghosts"] = c.ghosts
    if c.type == "scalar":
        # S * [2i sin(kz ds)][2i sin(kz dr)] is real and negative for a zero-phase wavelet
        # (ghosted data) -> +dx 2ik; without ghosts S is real and positive -> -dx 2ik
        k = 2 * np.pi * freqs / v
        num = 2j * k if c.dipole else np.ones_like(k)
        sign = 1.0 if c.ghosts else -1.0
        A = (sign * inner.dx * c.scalar_value * num * op.band_taper(freqs, c.band)).astype(np.complex128)
        info.update({"scalar_value": c.scalar_value, "dipole": c.dipole})
    else:
        sdep, rdep = depths(cfg, g)
        info.update({"angles": c.angles, "dipole": c.dipole, "wavelet": ds.wavelet.type,
                     "source_depth": sdep, "receiver_depth": rdep, "eps": c.eps})
        calib = None
        if model is not None:
            calib = op.calibrate_source(scale * model, g.offsets, g.dt, dmeta["nfft"], bins,
                                        (sdep, rdep), v, ds.wavelet.f0, tuple(c.calib_band),
                                        c.calib_max_offset, ghosts=c.ghosts,
                                        dim=3 if ds.propagation == "3d" else 2)
            info["calibration"] = {k: val for k, val in calib.items() if k not in ("freqs", "S_est")}
            info["calibration"].update({"model_scale_used": scale,
                                        "S_est_abs": np.abs(calib["S_est"]).tolist(),
                                        "S_est_phase": np.angle(calib["S_est"]).tolist()})
        if ds.wavelet.type == "estimated":
            if calib is None:
                raise ValueError("dataset.wavelet.type estimated needs a direct-wave model")
            S = calib["S_est"] * op.band_taper(freqs, [c.calib_band[0] / 2, c.calib_band[0],
                                                       c.band[2], c.band[3]]) + 0j
        else:
            f0 = ds.wavelet.f0 if ds.wavelet.f0 is not None else (calib or {}).get("ricker_f0")
            if f0 is None:
                raise ValueError("Ricker wavelet needs dataset.wavelet.f0 or a direct-wave "
                                 "model to estimate it (or use operator.type: scalar)")
            if c.source_scale is not None:
                s = c.source_scale
            elif calib is not None:
                s = calib["ricker_scale"]
            else:
                s = 1.0
                info["warning"] = ("no direct-wave model and no operator.source_scale: "
                                   "operator amplitude is arbitrary (fine for one-pass + adapt, "
                                   "wrong for iterative SRME)")
            info.update({"source_scale_used": s, "ricker_f0": f0})
            S = s * ricker_spectrum(freqs, f0) + 0j
        if c.angles == "vertical":
            A = op.vertical_operator(freqs, S, (sdep, rdep), inner.dx, v, c.eps, c.band, c.dipole,
                                     c.ghosts)
        else:
            kx = op.kx_axis(len(inner.nodes), inner.dx, c.kx_pad)
            A = op.kx_operator(freqs, kx, S, (sdep, rdep), inner.dx, v, c.eps, c.band, c.dipole,
                               c.ghosts, c.grazing_taper, c.grazing_eps)
            info["nkx"] = len(kx)
            info["grazing_taper"] = c.grazing_taper
            info["grazing_eps"] = c.grazing_eps
    info["antialias"] = c.antialias
    if not c.antialias:
        return A, None, info
    kx = op.kx_axis(len(inner.nodes), inner.dx, c.kx_pad)
    mask = op.antialias_mask(freqs, kx, inner.dx, v, c.antialias_taper)
    info.update({"nkx": len(kx), "antialias_taper": c.antialias_taper,
                 "alias_free_below_hz": v / (2 * inner.dx),
                 "antialias_offsets": c.antialias_offsets})
    masked = (A[:, None] if A.ndim == 1 else A) * mask
    if c.antialias_offsets is None:
        return masked, None, info
    return masked, A, info


def run(cfg: cfgmod.Config, force: bool = False, allow_stale: bool = False,
        variant: str | None = None) -> None:
    logger = log.get(STEP)
    c = cfg.operator
    up = StageReader(cfg, c.input, allow_stale=allow_stale)
    ing = find_upstream(cfg, up, "ingest", allow_stale)
    try:
        dre = StageReader(cfg, c.direct, allow_stale=allow_stale)
    except StageMissingError:
        dre = None
    with StageWriter(cfg, out_name(STEP, variant), force=force) as w:
        for r in (up, ing, dre):
            if r is not None:
                w.add_upstream(r)
        g = geometry(ing)
        dmeta = up.json("datamatrix.json")
        model = (np.asarray(ing.array("direct_model"), np.float64)
                 if (ing.path / "direct_model.npy").exists() else None)
        A, A_far, info = build(cfg, dmeta, g, model, model_scale(cfg, dre))
        axes = ["freq"] if A.ndim == 1 else ["freq", "kx"]
        w.save_array("A", A.astype(np.complex64), {"axes": axes})
        if A_far is not None:
            w.save_array("A_far", A_far.astype(np.complex64),
                         {"axes": ["freq"] if A_far.ndim == 1 else ["freq", "kx"],
                          "note": "unmasked operator, blended in beyond antialias_offsets[0]"})
        w.save_json("operator.json", info)
        if "calibration" in info:
            cal = info["calibration"]
            log.kv(logger, "source calibration", ricker_scale=f"{cal['ricker_scale']:.4g}",
                   ricker_f0=round(cal["ricker_f0"], 2), delay_ms=round(1e3 * cal["delay_s"], 2),
                   misfit_ricker=round(cal["misfit_ricker"], 3))
        if "warning" in info:
            logger.warning(info["warning"])
