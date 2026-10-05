"""Stage 4 — adapt: adaptive matching (L2, or hybrid L1 by IRLS) and subtraction.

Inputs: ``predict/pred.npy``, ``precondition/pre.npy`` (target, direct wave
removed) or ``ingest/fs.npy``, and ``ingest/fs.npy`` for the subtraction.

Outputs (``<run>/adapt/``):

* ``matched.npy``  float32 [shot, channel, time]  matched (adapted) prediction.
* ``demult.npy``   float32 [shot, channel, time]  fs - matched (direct wave kept,
                   comparable with the reference gh).
* ``filters.npy``  float32 [shot, win_x, win_t, 2L+1]  filters in lag order -L..L.
* ``windows.json`` window supports (samples/traces) and parameters.
* ``demult.su``, ``matched.su``  with the original fs headers.
* ``adapt_qc.json`` filter statistics (gain, centroid lag) and energy ratios.
"""

from __future__ import annotations

import numpy as np

from .. import config as cfgmod
from .. import geometry as geo
from .. import log
from ..adapt import matching
from ..adapt import windows as win
from ..store import StageReader, StageWriter
from .common import write_su_product

STAGE = "adapt"


def params(cfg: cfgmod.Config, dt: float) -> matching.Params:
    a = cfg.adapt
    return matching.Params(half_len=max(1, int(round(a.filter_len / 2 / dt))),
                           win_t=max(2, int(round(a.win_t / dt))), win_x=a.win_x,
                           overlap_t=a.overlap_t, overlap_x=a.overlap_x, damping=a.damping,
                           damping_floor=a.damping_floor, norm=a.method,
                           l1_iters=a.l1_iters, l1_eps=a.l1_eps)


def run(cfg: cfgmod.Config, force: bool = False, allow_stale: bool = False) -> None:
    logger = log.get(STAGE)
    up_i = StageReader(cfg, "ingest", allow_stale=allow_stale)
    up_p = StageReader(cfg, "predict", allow_stale=allow_stale)
    up_c = (StageReader(cfg, "precondition", allow_stale=allow_stale)
            if cfg.adapt.target == "pre" else None)
    with StageWriter(cfg, STAGE, force=force) as w:
        for u in (up_i, up_c, up_p):
            if u is not None:
                w.add_upstream(u)
        g = geo.Geometry.from_dict(up_i.json("geometry.json"))
        fs = up_i.array("fs")
        pred = up_p.array("pred")
        if up_c is not None:
            pre = up_c.array("pre")
            target = pre[:, pre.shape[1] - g.nchan:]
        else:
            target = fs
        if pred.shape != fs.shape:
            raise ValueError(f"prediction {pred.shape} vs data {fs.shape}")
        p = params(cfg, g.dt)
        wt = win.make(g.ns, p.win_t, p.overlap_t)
        wx = win.make(g.nchan, p.win_x, p.overlap_x)
        log.kv(logger, "windows", filter_taps=2 * p.half_len + 1, win_t=p.win_t, win_x=p.win_x,
               n_win_t=len(wt), n_win_x=len(wx))
        matched = w.create_array("matched", fs.shape, np.float32,
                                 {"axes": ["shot", "channel", "time"], "dt": g.dt})
        demult = w.create_array("demult", fs.shape, np.float32,
                                {"axes": ["shot", "channel", "time"], "dt": g.dt,
                                 "note": "fs - matched"})
        filters = w.create_array("filters", (g.nshot, len(wx), len(wt), 2 * p.half_len + 1),
                                 np.float32, {"axes": ["shot", "win_x", "win_t", "lag"],
                                              "lags": list(range(-p.half_len, p.half_len + 1))})
        for s in range(g.nshot):
            m, f = matching.match_gather(np.asarray(target[s]), np.asarray(pred[s]), p, wt, wx)
            matched[s] = m
            demult[s] = np.asarray(fs[s], np.float64) - m
            filters[s] = f
            if s % 50 == 0:
                logger.info(f"shot {s + 1}/{g.nshot}")
        for a in (matched, demult, filters):
            a.flush()
        w.save_json("windows.json", {
            "time": {"starts": wt.starts.tolist(), "stops": wt.stops.tolist()},
            "channel": {"starts": wx.starts.tolist(), "stops": wx.stops.tolist()},
            "half_len": p.half_len, "dt": g.dt, "damping": p.damping,
            "damping_floor": p.damping_floor, "norm": p.norm,
            "l1_iters": p.l1_iters if p.norm == "l1" else None,
            "l1_eps": p.l1_eps if p.norm == "l1" else None,
            "estimation_weight": "raw Hann bump (squared in LS)",
            "blend": "partition of unity (normalised Hann)"})
        F = np.asarray(filters, np.float64)
        gain = np.sqrt(np.sum(F**2, axis=-1))
        lags = np.arange(-p.half_len, p.half_len + 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            centroid = np.sum(F**2 * lags, axis=-1) / np.sum(F**2, axis=-1)
        live = gain > 0
        rms = lambda a: float(np.sqrt(np.mean(np.square(np.asarray(a), dtype=np.float64))))
        qc = {"filter_gain_median": float(np.median(gain[live])) if live.any() else None,
              "filter_gain_p05_p95": np.percentile(gain[live], [5, 95]).tolist() if live.any() else None,
              "filter_centroid_lag_median": float(np.nanmedian(centroid[live])) if live.any() else None,
              "windows_without_prediction": int((~live).sum()),
              "rms": {"fs": rms(fs), "target": rms(target), "pred": rms(pred),
                      "matched": rms(matched), "demult": rms(demult)}}
        w.save_json("adapt_qc.json", qc)
        log.kv(logger, "adaptive subtraction done", gain_median=qc["filter_gain_median"],
               rms_matched=qc["rms"]["matched"], rms_demult=qc["rms"]["demult"])
        if cfg.adapt.write_su:
            write_su_product(w, "demult.su", demult, up_i)
            write_su_product(w, "matched.su", matched, up_i)
