"""Step ``adapt`` — adaptive subtraction as a chain of interchangeable steps.

Inputs: the prediction step ``adapt.input`` (``pred``); the target step ``adapt.target``
(``data`` of a ``direct`` step, or ``fs`` of an ``ingest``); the ingest found upstream
(fs for the subtraction, headers); other prediction steps named as regressors; the
adapt stage named in ``adapt.init`` (optional starting model).

``adapt.chain`` lists the steps in order (any order, repeats allowed; see
:mod:`srme.adapt.steps` for the contract and the available steps). Step k receives
the target D and the model M (the prediction, or ``adapt.init``'s saved step, for
k = 0; step k-1's matched multiples afterwards), sorted into its gather domain
(``domain`` per step, default ``adapt.domain``), and the shared options ``zone``,
``band`` and ``protect``. This runner does the sorting, the I/O and the bookkeeping;
the steps are pure functions.

Outputs, per step k: ``<kk>_<step>/`` with ``matched.npy``, ``p_est.npy`` (= target -
matched), ``diagnostics.npz`` (per-gather arrays, stacked when shapes agree,
otherwise ``<key>/<gather index>``), ``gathers.json`` and ``step.json`` (resolved
parameters, spec hash, timing, rms). Final: ``matched.npy`` (x subtract_scale),
``demult.npy`` (= fs - matched; direct wave kept), ``data.npy`` (= target - matched,
the input of a second SRME pass), ``chain.json``, ``adapt_qc.json``, SU files.

Restart: ``from_step=k`` (``srme adapt --from-step k``) reuses steps 0..k-1 of the
existing output of this stage — only if their specification hashes (chained over
the steps, the inputs and ``adapt.init``) are unchanged and the stage is not stale —
and recomputes k.. (implies --force).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import time

import numpy as np

from .. import config as cfgmod
from .. import log
from ..adapt import sorting
from ..adapt import steps as stepsmod
from ..store import StageReader, StageWriter, stage_dir, step_of
from .common import find_upstream, geometry, out_name, wb_multiple_curve, write_su_product

STEP = "adapt"
CUBE_AXES = ["shot", "channel", "time"]


def step_dirname(k: int, c: cfgmod.ChainStepCfg) -> str:
    return f"{k:02d}_{c.step}"


def resolve_chain(cfg: cfgmod.Config, g) -> list[dict]:
    """Fully resolved specification of each chain step (defaults filled in)."""
    out = []
    for k, c in enumerate(cfg.adapt.chain):
        p = stepsmod.build_params(c.step, c.params, f"adapt.chain[{k}].params")
        prot = None
        if c.protect is not None:
            curve = c.protect.curve or wb_multiple_curve(cfg, g, c.protect.lead)
            prot = {"curve": curve, "taper": c.protect.taper}
        out.append({"index": k, "step": c.step, "name": c.name or c.step,
                    "dir": step_dirname(k, c),
                    "domain": sorting.canonical(c.domain or cfg.adapt.domain),
                    "params": stepsmod.params_dict(p),
                    "zone": dataclasses.asdict(c.zone) if c.zone else None,
                    "band": dataclasses.asdict(c.band) if c.band else None,
                    "protect": prot})
    return out


def spec_hashes(specs: list[dict], base: dict) -> list[str]:
    """Chained hashes: step k's hash covers ``base`` (inputs, init) and steps 0..k."""
    h, out = json.dumps(base, sort_keys=True, default=str), []
    for s in specs:
        h = hashlib.sha256((h + json.dumps(s, sort_keys=True, default=str)).encode()).hexdigest()
        out.append(h)
    return out


def _rms(a) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(a), dtype=np.float64))))


def _save_diagnostics(path, diags: list[dict]) -> dict:
    """diagnostics.npz: per key, stacked [ngather, ...] when shapes agree, else one
    entry per gather (``key/<i>``). Returns a summary of the scalar diagnostics."""
    arrays, summary = {}, {}
    for key in sorted({k for d in diags for k in d}):
        vals = [np.asarray(d[key]) for d in diags if key in d]
        if len(vals) == len(diags) and len({v.shape for v in vals}) == 1:
            arrays[key] = np.stack(vals)
            if vals[0].ndim == 0 and np.issubdtype(arrays[key].dtype, np.number):
                a = arrays[key].astype(float)
                summary[key] = {"mean": float(a.mean()), "min": float(a.min()),
                                "max": float(a.max()), "sum": float(a.sum())}
        else:
            for i, d in enumerate(diags):
                if key in d:
                    arrays[f"{key}/{i}"] = np.asarray(d[key])
    np.savez(path, **arrays)
    return summary


def select_channels(gs: list[sorting.Gather], channels) -> list[sorting.Gather]:
    """Gathers restricted to the traces of the given channels (tracf, 1-based); empty
    gathers dropped. In common-offset sections this keeps whole gathers, so a subset
    run equals the full run on those channels."""
    if channels is None:
        return gs
    keep = np.asarray(sorted(set(channels)), int) - 1
    out = []
    for ga in gs:
        m = np.isin(ga.ichan, keep)
        if m.any():
            out.append(sorting.Gather(ga.key, ga.ishot[m], ga.ichan[m]))
    return out


def run_chain_step(w: StageWriter, spec: dict, target, M, aux: dict, g, logger, channels=None,
                   workers: int = 1):
    """One chain step over all gathers of its domain (only the traces of ``channels``
    when given; the other traces keep the incoming model); writes its directory and
    returns (matched cube memmap, step summary)."""
    d = spec["dir"]
    w.path(d).mkdir()
    shape = target.shape
    meta = {"axes": CUBE_AXES, "dt": g.dt, "t0": g.t0, "step": spec["step"], "index": spec["index"]}
    matched = w.create_array(f"{d}/matched", shape, np.float32, meta)
    p_est = w.create_array(f"{d}/p_est", shape, np.float32, {**meta, "note": "target - matched"})
    p = stepsmod.build_params(spec["step"], spec["params"])
    wrap = stepsmod.Wrappers(band=spec["band"], zone=spec["zone"], protect=spec["protect"])
    gs = select_channels(sorting.gathers(g, spec["domain"]), channels)
    if channels is not None:
        matched[:] = M
        p_est[:] = (np.asarray(target, np.float64) - np.asarray(M, np.float64)).astype(np.float32)
    diags = []
    t0 = time.perf_counter()
    log.kv(logger, f"step {spec['index']}", step=spec["step"], name=spec["name"],
           domain=spec["domain"], gathers=len(gs), workers=workers)

    def jobs():
        for ga in gs:
            tm = sorting.trace_meta(g, ga)
            ctx = stepsmod.Ctx(dt=g.dt, t0=g.t0, offsets=tm["offsets"], src_x=tm["src_x"],
                               rec_x=tm["rec_x"], domain=spec["domain"], key=ga.key,
                               aux={k: ga.take(v) for k, v in aux.items()})
            yield ga.take(target), ga.take(M), ctx

    results = stepsmod.map_gathers(spec["step"], jobs(), p, wrap, workers)
    for i, (ga, (m, pe, diag)) in enumerate(zip(gs, results)):
        ga.put(matched, m)
        ga.put(p_est, pe)
        diags.append(diag)
        if i % 50 == 0:
            logger.info(f"{spec['domain']} gather {i + 1}/{len(gs)}")
    seconds = time.perf_counter() - t0
    matched.flush()
    p_est.flush()
    dsum = _save_diagnostics(w.path(f"{d}/diagnostics.npz"), diags)
    w.save_json(f"{d}/gathers.json", [list(ga.key) for ga in gs])
    summary = {**spec, "seconds": round(seconds, 3), "gathers": len(gs),
               "rms_target": _rms(target), "rms_model_in": _rms(M), "rms_matched": _rms(matched),
               "rms_p_est": _rms(p_est), "diagnostics": dsum}
    return matched, summary


def _reuse(cfg, stage: str, specs, hashes, k: int):
    """Check that steps 0..k-1 of the existing output can be reused; return its reader."""
    old_dir = stage_dir(cfg, stage)
    if not (old_dir / "provenance.json").exists():
        raise ValueError(f"--from-step {k}: no existing '{stage}' output to restart from")
    old = StageReader(cfg, stage, allow_stale=True)
    if old.stale:
        raise ValueError(f"--from-step {k}: '{stage}' is stale ({'; '.join(old.stale)}); "
                         f"rerun the whole chain")
    if not (old.path / "chain.json").exists():
        raise ValueError(f"--from-step {k}: '{stage}' was not written by a chain")
    prev = old.json("chain.json")
    if len(prev) < k:
        raise ValueError(f"--from-step {k}: '{stage}' has only {len(prev)} steps")
    for j in range(k):
        if prev[j]["hash"] != hashes[j]:
            raise ValueError(f"--from-step {k}: step {j} ({specs[j]['name']}) or its inputs "
                             f"changed since '{stage}' was written; restart from step {j} or earlier")
    return old, prev


def _copy_dir(src, dst) -> None:
    def link(a, b):
        try:
            os.link(a, b)
        except OSError:
            shutil.copy2(a, b)
    shutil.copytree(src, dst, copy_function=link)


def run(cfg: cfgmod.Config, force: bool = False, allow_stale: bool = False,
        variant: str | None = None, from_step: int | None = None) -> None:
    logger = log.get(STEP)
    c = cfg.adapt
    stage = out_name(STEP, variant)
    upp = StageReader(cfg, c.input, allow_stale=allow_stale)
    upt = StageReader(cfg, c.target, allow_stale=allow_stale)
    ing = find_upstream(cfg, upp, "ingest", allow_stale)
    extra: dict[str, StageReader] = {}
    for ch in c.chain:
        spec = stepsmod.get(ch.step)
        for src in spec.aux(stepsmod.build_params(ch.step, ch.params)):
            if src not in extra:
                extra[src] = StageReader(cfg, src, allow_stale=allow_stale)
    rinit = StageReader(cfg, c.init.stage, allow_stale=allow_stale) if c.init else None
    g = geometry(ing)
    specs = resolve_chain(cfg, g)
    if c.channels is not None and max(c.channels) > g.nchan:
        raise ValueError(f"adapt.channels: the data have {g.nchan} channels")
    base = {"input": c.input, "target": c.target, "aux": sorted(extra),
            "channels": sorted(set(c.channels)) if c.channels is not None else None,
            "init": dataclasses.asdict(c.init) if c.init else None,
            "upstream": {r.stage: r.provenance.get("outputs_sha256", {})
                         for r in [upp, upt, ing, *extra.values()] + ([rinit] if rinit else [])}}
    hashes = spec_hashes(specs, base)
    k0 = 0
    if from_step:
        if not 0 <= from_step <= len(specs):
            raise ValueError(f"--from-step must be in 0..{len(specs)}")
        old, prev = _reuse(cfg, stage, specs, hashes, from_step)
        k0, force = from_step, True
    with StageWriter(cfg, stage, force=force) as w:
        for r in [upp, upt, ing, *extra.values()] + ([rinit] if rinit else []):
            w.add_upstream(r)
        fs = np.asarray(ing.array("fs"))
        if step_of(c.target) == "ingest":
            target = np.asarray(upt.array("fs"))
        elif step_of(c.target) == "direct":
            target = np.asarray(upt.array("data"))
        else:
            raise ValueError("adapt.target must be a direct or ingest step")
        aux = {"pred": np.asarray(upp.array("pred"))}
        for name, r in extra.items():
            aux[name] = np.asarray(r.array("pred"))
        for name, a in aux.items():
            if a.shape != fs.shape:
                raise ValueError(f"prediction '{name}' {a.shape} vs data {fs.shape}")
        if rinit is not None:
            ichain = rinit.json("chain.json")
            j = c.init.step if c.init.step >= 0 else len(ichain) + c.init.step
            if not 0 <= j < len(ichain):
                raise ValueError(f"adapt.init.step {c.init.step}: '{rinit.stage}' has "
                                 f"{len(ichain)} steps")
            M = np.asarray(rinit.array(f"{ichain[j]['dir']}/matched"))
            log.kv(logger, "initial model", stage=rinit.stage, step=ichain[j]["dir"])
        else:
            M = aux["pred"]
        summary = []
        for k, spec in enumerate(specs):
            if k < k0:
                _copy_dir(old.path / prev[k]["dir"], w.path(spec["dir"]))
                M = np.load(w.path(f"{spec['dir']}/matched.npy"), mmap_mode="r")
                summary.append({**prev[k], "reused": True})
                log.kv(logger, f"step {k} reused", step=spec["step"], name=spec["name"])
                continue
            M, s = run_chain_step(w, spec, target, M, aux, g, logger, c.channels, c.workers)
            s["hash"] = hashes[k]
            w.save_json(f"{spec['dir']}/step.json", s)
            summary.append(s)
            log.kv(logger, f"step {k} done", name=spec["name"], seconds=s["seconds"],
                   rms_p_est=round(s["rms_p_est"], 6))
        w.extra["adapt_chain"] = {"hashes": hashes, "reused_steps": k0}
        matched = (c.subtract_scale * np.asarray(M, np.float64)).astype(np.float32)
        demult = (np.asarray(fs, np.float64) - matched).astype(np.float32)
        # target - matched: multiple-attenuated data in the target's state (direct wave
        # removed when the target is a direct step) -> input of a second SRME pass
        w.save_array("data", (np.asarray(target, np.float64) - matched).astype(np.float32),
                     {"axes": CUBE_AXES, "dt": g.dt, "t0": g.t0,
                      "note": "target - matched: input for a second SRME pass (nearoffset.input)"})
        w.save_array("matched", matched, {"axes": CUBE_AXES, "dt": g.dt})
        w.save_array("demult", demult, {"axes": CUBE_AXES, "dt": g.dt, "note": "fs - matched"})
        w.save_json("chain.json", summary)
        w.save_json("adapt_qc.json", {"steps": len(specs), "target": c.target,
                                      "subtract_scale": c.subtract_scale,
                                      "prediction": c.input,
                                      "channels": base["channels"],
                                      "init": base["init"],
                                      "rms": {"fs": _rms(fs), "target": _rms(target),
                                              "pred": _rms(aux["pred"]),
                                              "matched": _rms(matched), "demult": _rms(demult)}})
        if c.write_su:
            write_su_product(w, "demult.su", demult, ing)
            write_su_product(w, "matched.su", matched, ing)
