"""Step ``direct`` — direct-wave removal.

Input: ``ingest`` (fs cube, trace map, geometry, optional direct_model).

Methods (``direct.method``):
* ``model``: subtract ``scale * model``. With ``dataset.direct_model.scale_mode: fit``
  the scale is ``dataset.direct_model.scale`` times a least-squares factor fitted
  on the data around the direct arrival (offsets <= ``fit_max_offset``). The fitted
  factor is always measured and reported, whichever mode is used.
* ``mute``: top mute along |h| / v + shift (v = water velocity by default).
* ``none``; ``auto`` = model if a model is configured, else mute.

Outputs: ``data.npy`` float32 [shot, channel, time] (recorded geometry, missing traces
zero), ``direct_qc.json`` (method, scale used, fitted factor, residual in dB).
"""

from __future__ import annotations

import numpy as np

from .. import config as cfgmod
from .. import log
from ..precond import direct as dmod
from ..store import StageReader, StageWriter
from .common import geometry, out_name

STEP = "direct"


def arrival_window(offsets, nt, dt, v, t0=0.0, before=0.05, after=0.10, max_offset=1000.0):
    """Mask [nchan, nt] around the linear arrival |h| / v for |h| <= max_offset."""
    t = t0 + dt * np.arange(nt)
    ta = np.abs(np.asarray(offsets, float))[:, None] / v
    m = (t[None, :] >= ta - before) & (t[None, :] <= ta + after)
    m[np.abs(np.asarray(offsets)) > max_offset] = False
    return m


def fit_factor(data: np.ndarray, model: np.ndarray, mask: np.ndarray) -> float:
    """LS factor a minimising || data - a * model || over ``mask`` (all shots)."""
    d = np.asarray(data, np.float64)[:, mask]
    m = np.broadcast_to(np.asarray(model, np.float64)[mask], d.shape)
    den = float(np.sum(m * m))
    return float(np.sum(d * m) / den) if den > 0 else 1.0


def residual_db(before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> float | None:
    b = np.sqrt(np.mean(np.square(np.asarray(before, np.float64)[:, mask])))
    a = np.sqrt(np.mean(np.square(np.asarray(after, np.float64)[:, mask])))
    return float(20 * np.log10(a / b)) if a > 0 and b > 0 else None


def run(cfg: cfgmod.Config, force: bool = False, allow_stale: bool = False,
        variant: str | None = None) -> None:
    logger = log.get(STEP)
    dc, dm = cfg.direct, cfg.dataset.direct_model
    up = StageReader(cfg, dc.input, allow_stale=allow_stale)
    with StageWriter(cfg, out_name(STEP, variant), force=force) as w:
        w.add_upstream(up)
        g = geometry(up)
        fs = np.array(up.array("fs"))
        present = np.asarray(up.array("trace_map")) >= 0
        has_model = (up.path / "direct_model.npy").exists()
        method = dc.method if dc.method != "auto" else ("model" if has_model else "mute")
        if method == "model" and not has_model:
            raise ValueError(f"direct.method model: no direct_model in '{dc.input}'")
        v = cfg.mute_velocity()
        win = arrival_window(g.offsets, g.ns, g.dt, v, g.t0, max_offset=dc.fit_max_offset)
        qc: dict = {"method": method, "window": f"|h|/{v:g} - 0.05 .. + 0.10 s, "
                                                f"|h| <= {dc.fit_max_offset:g} m"}
        if has_model:
            model = np.asarray(up.array("direct_model"), np.float64)
            factor = fit_factor(fs, dm.scale * model, win)
            qc.update({"model_scale": dm.scale, "fitted_factor": factor,
                       "scale_mode": dm.scale_mode})
            log.kv(logger, "direct-wave model fit", fitted_factor=round(factor, 5),
                   note="data = factor * scale * model")
        if method == "model":
            scale = dm.scale * (qc["fitted_factor"] if dm.scale_mode == "fit" else 1.0)
            out = dmod.remove_exact(fs, model.astype(np.float32), scale)
            qc["scale_used"] = scale
        elif method == "mute":
            out = dmod.remove_mute(fs, g.offsets, g.dt, v, dc.mute_shift, dc.mute_taper, g.t0)
            qc.update({"mute_velocity": v, "mute_shift": dc.mute_shift,
                       "mute_taper": dc.mute_taper})
        else:
            out = fs.astype(np.float32)
        out[~present] = 0.0
        if win.any():
            qc["residual_db"] = residual_db(fs, out, win)
        log.kv(logger, "direct wave", **{k: qc[k] for k in ("method", "residual_db",
                                                             "scale_used") if k in qc})
        w.save_array("data", out, {"axes": ["shot", "channel", "time"], "dt": g.dt,
                                   "t0": g.t0, "direct_wave": method})
        w.save_json("direct_qc.json", qc)
