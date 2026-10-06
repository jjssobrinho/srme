"""Step ``adapt`` — adaptive matching and subtraction, as a sequence of passes.

Inputs: the prediction step ``adapt.input`` (``pred``); the target step ``adapt.target``
(``data`` of a ``direct`` step, or ``fs`` of an ``ingest``); the ingest found upstream
(fs for the subtraction, headers); other prediction steps named as regressors.

Each pass (``adapt.passes[i]``) has its own method (l2/l1), domain (shot gathers or
common-offset sections), filter length, windows and damping, and fits one filter per
regressor jointly. A pass can be limited to a time/offset zone (tmin/tmax/hmin/hmax,
cosine edges) and its filters can be capped per window (max_gain: matched vs
prediction; max_energy_ratio: matched vs data). ``adapt.subtract_scale`` weights
the final subtraction (matched is stored already scaled). Regressors: ``pred`` (this step's input prediction),
``<step>[@variant]`` (another prediction), ``previous`` (the previous pass's matched
prediction), each optionally ``:hilbert`` (90-degree phase rotation).
Targets: ``data`` (match to the data; the pass's matched prediction replaces the
previous one) or ``residual`` (match to the previous pass's residual; the pass's
result is added to the previous matched prediction — cascaded subtraction).

Outputs: ``matched.npy``, ``demult.npy`` (= fs - matched; direct wave kept),
``data.npy`` (= target - matched, the input of a second SRME pass),
``pass<i>_matched.npy`` and ``pass<i>_filters.npy`` per pass, ``passes.json``,
``adapt_qc.json``, ``demult.su`` / ``matched.su``.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert

from .. import config as cfgmod
from .. import log
from ..adapt import matching
from ..adapt import windows as win
from ..store import StageReader, StageWriter, step_of
from .common import find_upstream, geometry, out_name, write_su_product

STEP = "adapt"


def pass_params(pc: cfgmod.PassCfg, dt: float) -> matching.Params:
    return matching.Params(half_len=max(1, int(round(pc.filter_len / 2 / dt))),
                           win_t=max(2, int(round(pc.win_t / dt))), win_x=pc.win_x,
                           overlap_t=pc.overlap_t, overlap_x=pc.overlap_x, damping=pc.damping,
                           damping_floor=pc.damping_floor, norm=pc.method,
                           l1_iters=pc.l1_iters, l1_eps=pc.l1_eps, max_gain=pc.max_gain,
                           max_energy_ratio=pc.max_energy_ratio, gain_mode=pc.gain_mode,
                           extra_damping=pc.extra_damping)


def _ramp(x, lo, hi, taper):
    """1 inside [lo, hi] (None = unbounded), cosine ramps of ``taper`` inside the edges."""
    w = np.ones_like(np.asarray(x, float))
    for edge, sign in ((lo, 1.0), (hi, -1.0)):
        if edge is None:
            continue
        u = sign * (np.asarray(x, float) - edge)
        r = np.clip(u / taper, 0.0, 1.0) if taper > 0 else (u >= 0).astype(float)
        w = w * (0.5 - 0.5 * np.cos(np.pi * r))
    return w


def zone_weights(pc: cfgmod.PassCfg, offsets, nt: int, dt: float, t0: float = 0.0) -> np.ndarray:
    """Z[channel, t] in [0, 1]: where this pass acts."""
    t = t0 + dt * np.arange(nt)
    wt = _ramp(t, pc.tmin, pc.tmax, pc.zone_taper_t)
    wh = _ramp(np.abs(np.asarray(offsets, float)), pc.hmin, pc.hmax, pc.zone_taper_h)
    return wh[:, None] * wt[None, :]


def rotate90(cube: np.ndarray) -> np.ndarray:
    """90-degree phase rotation along time (imaginary part of the analytic signal)."""
    return np.imag(hilbert(np.asarray(cube, np.float64), axis=-1)).astype(np.float32)


def match_cube(target: np.ndarray, regs: list[np.ndarray], p: matching.Params,
               domain: str, log_fn=None, stats: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Match regressors [shot, chan, t] to target over shot gathers or common-offset
    sections. Returns (matched cube, filters [ngather, nwx, nwt, nreg, 2L+1])."""
    ns, nc, nt = target.shape
    ngather = ns if domain == "shot" else nc
    ntr = nc if domain == "shot" else ns
    wt = win.make(nt, p.win_t, p.overlap_t)
    wx = win.make(ntr, p.win_x, p.overlap_x)
    out = np.zeros(target.shape, np.float32)
    filt = np.zeros((ngather, len(wx), len(wt), len(regs), 2 * p.half_len + 1), np.float32)

    def get(a, k):
        return np.asarray(a[k] if domain == "shot" else a[:, k])

    for k in range(ngather):
        m, f = matching.match_gather(get(target, k), [get(r, k) for r in regs], p, wt, wx, stats)
        if domain == "shot":
            out[k] = m
        else:
            out[:, k] = m
        filt[k] = f
        if log_fn and k % 50 == 0:
            log_fn(f"{domain} gather {k + 1}/{ngather}")
    return out, filt


def run(cfg: cfgmod.Config, force: bool = False, allow_stale: bool = False,
        variant: str | None = None) -> None:
    logger = log.get(STEP)
    c = cfg.adapt
    upp = StageReader(cfg, c.input, allow_stale=allow_stale)
    upt = StageReader(cfg, c.target, allow_stale=allow_stale)
    ing = find_upstream(cfg, upp, "ingest", allow_stale)
    extra: dict[str, StageReader] = {}
    for pc in c.passes:
        for r in pc.regressors:
            src = r.split(":")[0]
            if src not in ("pred", "previous") and src not in extra:
                extra[src] = StageReader(cfg, src, allow_stale=allow_stale)
    with StageWriter(cfg, out_name(STEP, variant), force=force) as w:
        for r in [upp, upt, ing, *extra.values()]:
            w.add_upstream(r)
        g = geometry(ing)
        fs = np.asarray(ing.array("fs"))
        if step_of(c.target) == "ingest":
            target = np.asarray(upt.array("fs"))
        elif step_of(c.target) == "direct":
            target = np.asarray(upt.array("data"))
        else:
            raise ValueError("adapt.target must be a direct or ingest step")
        preds = {"pred": np.asarray(upp.array("pred"))}
        for name, r in extra.items():
            preds[name] = np.asarray(r.array("pred"))
        for name, a in preds.items():
            if a.shape != fs.shape:
                raise ValueError(f"prediction '{name}' {a.shape} vs data {fs.shape}")
        rotated: dict[str, np.ndarray] = {}
        matched = None
        summary = []
        for i, pc in enumerate(c.passes):
            p = pass_params(pc, g.dt)
            regs = []
            for r in pc.regressors:
                src, _, tr = r.partition(":")
                base = matched if src == "previous" else preds[src]
                if tr == "hilbert":
                    key = f"{src}:{i}" if src == "previous" else src
                    if key not in rotated:
                        rotated[key] = rotate90(base)
                    base = rotated[key]
                regs.append(base)
            tgt = target if pc.target == "data" else target - matched
            log.kv(logger, f"pass {i}", name=pc.name, method=pc.method, domain=pc.domain,
                   regressors=pc.regressors, target=pc.target, taps=2 * p.half_len + 1,
                   win_t=p.win_t, win_x=p.win_x)
            st: dict = {}
            m_i, f_i = match_cube(tgt, regs, p, pc.domain, logger.info, st)
            zoned = any(v is not None for v in (pc.tmin, pc.tmax, pc.hmin, pc.hmax))
            if zoned:
                Z = zone_weights(pc, g.offsets, g.ns, g.dt, g.t0)[None]
                m_i = (Z * m_i).astype(np.float32)
                if pc.target == "data" and matched is not None:
                    m_i = m_i + ((1 - Z) * matched).astype(np.float32)   # keep previous outside
            matched = m_i if pc.target == "data" else matched + m_i
            w.save_array(f"pass{i}_matched", m_i, {"axes": ["shot", "channel", "time"],
                                                   "pass": i, "target": pc.target})
            w.save_array(f"pass{i}_filters", f_i,
                         {"axes": ["gather", "win_x", "win_t", "regressor", "lag"],
                          "domain": pc.domain, "regressors": pc.regressors,
                          "lags": list(range(-p.half_len, p.half_len + 1))})
            res = target - matched
            summary.append({"pass": i, **pc.__dict__, "taps": 2 * p.half_len + 1,
                            "windows": st.get("windows", 0),
                            "windows_capped_gain": st.get("capped_gain", 0),
                            "windows_capped_energy": st.get("capped_energy", 0),
                            "rms_target": float(np.sqrt(np.mean(np.square(tgt, dtype=np.float64)))),
                            "rms_matched": float(np.sqrt(np.mean(np.square(m_i, dtype=np.float64)))),
                            "rms_residual": float(np.sqrt(np.mean(np.square(res, dtype=np.float64))))})
        matched = (c.subtract_scale * np.asarray(matched, np.float64)).astype(np.float32)
        demult = (np.asarray(fs, np.float64) - matched).astype(np.float32)
        # target - matched: multiple-attenuated data in the target's state (direct wave
        # removed when the target is a direct step) -> input of a second SRME pass
        w.save_array("data", (np.asarray(target, np.float64) - matched).astype(np.float32),
                     {"axes": ["shot", "channel", "time"], "dt": g.dt, "t0": g.t0,
                      "note": "target - matched: input for a second SRME pass (nearoffset.input)"})
        w.save_array("matched", matched.astype(np.float32),
                     {"axes": ["shot", "channel", "time"], "dt": g.dt})
        w.save_array("demult", demult, {"axes": ["shot", "channel", "time"], "dt": g.dt,
                                        "note": "fs - matched"})
        w.save_json("passes.json", summary)
        rms = lambda a: float(np.sqrt(np.mean(np.square(np.asarray(a), dtype=np.float64))))
        w.save_json("adapt_qc.json", {"passes": len(c.passes), "target": c.target,
                                      "subtract_scale": c.subtract_scale,
                                      "prediction": c.input,
                                      "rms": {"fs": rms(fs), "target": rms(target),
                                              "pred": rms(preds["pred"]),
                                              "matched": rms(matched), "demult": rms(demult)}})
        if c.write_su:
            write_su_product(w, "demult.su", demult, ing)
            write_su_product(w, "matched.su", matched, ing)
