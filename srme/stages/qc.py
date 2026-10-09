"""Step ``qc`` — metrics and figures, comparing adapt and/or predict variants.

Inputs: the steps listed in ``qc.compare``: adapt steps (demult, matched and —
through provenance — their prediction, plus p0 when it is iterative) and/or predict
steps (prediction fidelity only); the ingest found upstream (fs and the optional
references gh / mult).

The SAME mute is applied to every dataset: ``qc.mute_curve``, or the first
water-bottom multiple derived from ``dataset.water_depth``, or none.
Defaults derived from the data when not configured: time windows (3 equal, from the
mute to the end of the record), offset bands (3 equal), plotted channels (4 spread
over the cable), edge width (ceil(max_offset / (2 shot_step))).

Adapt chains (``qc.per_step``): every step k of a compared adapt stage with more
than one step (or a subtract_scale != 1) is also a candidate ``<stage>/<kk>_<step>``
(demult_k = fs - matched_k), with incremental metrics: the change of residual
multiples and of primary damage (corr / energy ratio vs gh) relative to step k-1
(the input fs for k = 0), and what the step removed, removed_k = matched_k -
matched_{k-1}: its energy relative to mult and its correlation with gh (primary
damage caused by that step). One summary row per step in ``qc_summary.md``;
``figures/chain_*`` show fs, P_est and removed_k of every step with fs's clip.

Outputs: ``metrics.json`` (per region x window x band and per candidate: residual
multiples, corr / energy ratio vs gh, fidelity of matched and pred vs mult; focus
cases; per-shot curves; per-step chain tables), ``qc_summary.md``, ``figures/``.
"""

from __future__ import annotations

import json

import numpy as np

from .. import config as cfgmod
from .. import geometry as geo
from .. import log
from ..adapt import gate as gatemod
from ..adapt import sorting
from ..adapt import steps as stepsmod
from ..qc import errors as errmod
from ..qc import figures as fig
from ..qc import paired as pairmod
from ..qc import metrics as mt
from ..qc import mute as mutemod
from ..store import StageReader, StageWriter, step_of
from .common import find_upstream, geometry, out_name, qc_mute_curve
from .adapt import select_channels

STEP = "qc"


def edge_width(g: geo.Geometry, edge_shots: int | None) -> int:
    if edge_shots is not None:
        return int(edge_shots)
    if g.nshot < 2:
        return 0
    step = float(np.median(np.diff(g.shot_x)))
    return int(np.ceil(np.max(np.abs(g.offsets)) / (2 * step)))


def regions(nshot: int, edge: int) -> dict[str, np.ndarray]:
    idx = np.arange(nshot)
    out = {"all": idx}
    if nshot > 2 * edge and edge > 0:
        out.update({"centre": idx[edge:nshot - edge], "left_edge": idx[:edge],
                    "right_edge": idx[nshot - edge:]})
    return out


def auto_windows(g, curve, n: int = 3) -> list[list[float]]:
    t_end = g.t0 + g.ns * g.dt
    t_start = float(min(p[1] for p in curve)) if curve else g.t0
    e = np.linspace(t_start, t_end, n + 1)
    return [[round(float(a), 3), round(float(b), 3)] for a, b in zip(e[:-1], e[1:])]


def auto_bands(g, n: int = 3) -> list[list[float]]:
    e = np.linspace(0.0, float(np.max(np.abs(g.offsets))), n + 1)
    return [[float(a), float(b)] for a, b in zip(e[:-1], e[1:])]


def auto_channels(nchan: int) -> list[int]:
    return sorted({1, max(1, round(nchan * 0.09)), max(1, round(nchan * 0.53)),
                   max(1, nchan - 4)})


class Diff:
    """Lazy a - b of two cubes (indexing reads only the requested part)."""

    def __init__(self, a, b):
        self.a, self.b = a, b
        self.shape = a.shape

    def __getitem__(self, k):
        a = np.asarray(self.a[k], np.float64)
        return a if self.b is None else a - np.asarray(self.b[k], np.float64)


def chain_candidates(name: str, ra: StageReader, fs, pred) -> dict:
    """Per-step candidates of an adapt stage written by a chain (empty when the chain
    has a single step whose output is the final one)."""
    if not (ra.path / "chain.json").exists():
        return {}
    steps = ra.json("chain.json")
    scale = ra.json("adapt_qc.json").get("subtract_scale", 1.0)
    if len(steps) < 2 and scale == 1.0:
        return {}
    out, prev = {}, None
    for st in steps:
        m = ra.array(f"{st['dir']}/matched")
        out[f"{name}/{st['dir']}"] = {
            "demult": Diff(fs, m), "matched": m, "pred": pred, "removed": Diff(m, prev),
            "chain": name, "step": st}
        prev = m
    return out


def load_candidates(cfg, allow_stale):
    """{label: {"demult", "matched", "pred"}} for each compared adapt step, plus
    "<predict>:p0" candidates for iterative predictions; readers used; the ingest."""
    cands: dict[str, dict] = {}
    used: list[StageReader] = []
    ing = None
    for name in cfg.qc.compare:
        if step_of(name) == "predict":          # prediction only: fidelity, no subtraction
            rp = StageReader(cfg, name, allow_stale=allow_stale)
            used.append(rp)
            cands[name] = {"demult": None, "matched": None, "pred": rp.array("pred")}
            if (rp.path / "p0.npy").exists():
                cands[f"{name}:p0"] = {"demult": rp.array("p0"), "matched": None, "pred": None}
            ing = ing or find_upstream(cfg, rp, "ingest", allow_stale)
            continue
        if step_of(name) != "adapt":
            raise ValueError(f"qc.compare: '{name}' is not an adapt or predict step")
        ra = StageReader(cfg, name, allow_stale=allow_stale)
        used.append(ra)
        pred_name = next((u for u in ra.provenance.get("upstream", {})
                          if step_of(u) == "predict"), None)
        rp = StageReader(cfg, pred_name, allow_stale=allow_stale) if pred_name else None
        cands[name] = {"demult": ra.array("demult"), "matched": ra.array("matched"),
                       "pred": rp.array("pred") if rp is not None else None, "pred_name": pred_name}
        ing = ing or find_upstream(cfg, ra, "ingest", allow_stale)
        if cfg.qc.per_step:
            cands.update(chain_candidates(name, ra, ing.array("fs"), cands[name]["pred"]))
        if rp is not None and (rp.path / "p0.npy").exists() and f"{pred_name}:p0" not in cands:
            cands[f"{pred_name}:p0"] = {"demult": rp.array("p0"), "matched": None, "pred": None}
    used.append(ing)
    return cands, used, ing


def accumulate(refs: dict, cands: dict, W, tmask, bmask, shots=None) -> dict[str, np.ndarray]:
    """Per-shot sums [nshot, nwin, nband] of energies / cross products of muted data."""
    nshot = refs["fs"].shape[0]
    shots = range(nshot) if shots is None else shots
    shape = (nshot, tmask.shape[0], bmask.shape[0])
    S: dict[str, np.ndarray] = {}

    def add(key, s, a, b):
        S.setdefault(key, np.zeros(shape))[s] = mt.gather_sums(a, b, tmask, bmask)

    for s in shots:
        r = {k: np.asarray(v[s], np.float64) * W for k, v in refs.items()}
        add("e_fs", s, r["fs"], r["fs"])
        if "gh" in r:
            add("e_gh", s, r["gh"], r["gh"])
            add("e_fs_minus_gh", s, r["fs"] - r["gh"], r["fs"] - r["gh"])
            add("x_fs_gh", s, r["fs"], r["gh"])
        if "mult" in r:
            add("e_mult", s, r["mult"], r["mult"])
        for lab, c in cands.items():
            if c["demult"] is not None:
                d = np.asarray(c["demult"][s], np.float64) * W
                add(f"e_{lab}", s, d, d)
                if "gh" in r:
                    add(f"e_{lab}_minus_gh", s, d - r["gh"], d - r["gh"])
                    add(f"x_{lab}_gh", s, d, r["gh"])
            for kind in ("matched", "pred"):
                if c.get(kind) is not None and "mult" in r:
                    a = np.asarray(c[kind][s], np.float64) * W
                    add(f"e_{lab}.{kind}", s, a, a)
                    add(f"x_{lab}.{kind}_mult", s, a, r["mult"])
            if c.get("removed") is not None:
                a = c["removed"][s] * W
                add(f"e_{lab}.removed", s, a, a)
                if "gh" in r:
                    add(f"x_{lab}.removed_gh", s, a, r["gh"])
    return S


def summarize(S: dict, labels: list[str]) -> dict:
    out = {}
    if "e_fs_minus_gh" in S and "e_mult" in S:
        out["input"] = {"residual_multiples": mt.rms_ratio(S["e_fs_minus_gh"], S["e_mult"]).tolist(),
                        "corr_with_gh": mt.corr(S["x_fs_gh"], S["e_fs"], S["e_gh"]).tolist(),
                        "energy_ratio_to_gh": mt.energy_ratio(S["e_fs"], S["e_gh"]).tolist()}
    for lab in labels:
        m: dict = {}
        if f"e_{lab}_minus_gh" in S and "e_mult" in S:
            m["residual_multiples"] = mt.rms_ratio(S[f"e_{lab}_minus_gh"], S["e_mult"]).tolist()
            m["corr_with_gh"] = mt.corr(S[f"x_{lab}_gh"], S[f"e_{lab}"], S["e_gh"]).tolist()
            m["energy_ratio_to_gh"] = mt.energy_ratio(S[f"e_{lab}"], S["e_gh"]).tolist()
        for kind in ("matched", "pred"):
            if f"x_{lab}.{kind}_mult" in S:
                m[f"{kind}_fidelity"] = mt.corr(S[f"x_{lab}.{kind}_mult"], S[f"e_{lab}.{kind}"],
                                                S["e_mult"]).tolist()
        if f"e_{lab}.removed" in S and "e_mult" in S:
            m["removed_energy_vs_mult"] = mt.energy_ratio(S[f"e_{lab}.removed"], S["e_mult"]).tolist()
        if f"x_{lab}.removed_gh" in S:
            m["removed_corr_with_gh"] = mt.corr(S[f"x_{lab}.removed_gh"], S[f"e_{lab}.removed"],
                                                S["e_gh"]).tolist()
        out[lab] = m
    return out


def run(cfg: cfgmod.Config, force: bool = False, allow_stale: bool = False,
        variant: str | None = None) -> None:
    logger = log.get(STEP)
    q = cfg.qc
    cands, used, ing = load_candidates(cfg, allow_stale)
    with StageWriter(cfg, out_name(STEP, variant), force=force) as w:
        for u in used:
            w.add_upstream(u)
        g = geometry(ing)
        refs = {k: ing.array(k) for k in ("fs", "gh", "mult") if (ing.path / f"{k}.npy").exists()}
        curve = qc_mute_curve(cfg, g)
        if curve is None:
            logger.warning("no qc.mute_curve and no dataset.water_depth: metrics without mute")
            W = np.ones((g.nchan, g.ns))
        else:
            W = mutemod.weights(g.offsets, g.ns, g.dt, curve, q.mute_taper, q.mute_side, g.t0)
        if q.channels is not None:              # subset: every metric on these traces only
            if max(q.channels) > g.nchan:
                raise ValueError(f"qc.channels: the data have {g.nchan} channels")
            W = np.where(np.isin(np.arange(g.nchan), np.asarray(q.channels) - 1)[:, None], W, 0.0)
        windows = q.windows or auto_windows(g, curve)
        bands = q.offset_bands or auto_bands(g)
        win_list = [list(x) for x in windows] + [[g.t0, g.t0 + g.ns * g.dt + 1.0]]
        band_list = [list(x) for x in bands] + [[0.0, 1e9]]
        tmask = mt.window_masks(g.ns, g.dt, win_list, g.t0)
        bmask = mt.band_masks(g.offsets, band_list)
        labels = list(cands)
        log.kv(logger, "candidates", labels=labels, references=sorted(refs))
        S = accumulate(refs, cands, W, tmask, bmask)
        n_edge = edge_width(g, q.edge_shots)
        regs = regions(g.nshot, n_edge)
        out = {"mute": {"curve": curve, "taper": q.mute_taper, "side": q.mute_side},
               "channels": q.channels,
               "edge_shots": n_edge,
               "cable_side": "receivers at x < sx (left_edge: bounce points before the first "
                             "shot)" if g.cable_side < 0 else "receivers at x > sx",
               "windows": [f"{a:g}-{b:g}s" for a, b in windows] + ["all"],
               "offset_bands": [f"{a:g}-{b:g}m" for a, b in bands] + ["all"],
               "candidates": labels,
               "regions": {name: {"shots": [int(idx[0]), int(idx[-1])], "n": int(len(idx)),
                                  **summarize({k: v[idx].sum(axis=0) for k, v in S.items()}, labels)}
                           for name, idx in regs.items()}}
        out["per_shot"] = {"shot_x": g.shot_x.tolist(),
                           **summarize({k: v[:, -1, -1] for k, v in S.items()}, labels)}
        out["focus"] = {}
        for fc in q.focus:
            ch = [c - 1 for c in fc.channels if 1 <= c <= g.nchan]
            if not ch:
                continue
            tm = mt.window_masks(g.ns, g.dt, [[fc.tmin, fc.tmax]], g.t0)
            bm = np.zeros((1, g.nchan), bool)
            bm[0, ch] = True
            Sf = accumulate(refs, cands, W, tm, bm)
            out["focus"][fc.name] = {"channels": fc.channels, "window_s": [fc.tmin, fc.tmax],
                                     **{name: summarize({k: v[idx].sum(axis=0) for k, v in Sf.items()},
                                                        labels) for name, idx in regs.items()}}
        out["chains"] = chain_tables(out, cands)
        if q.paired.enabled and "gh" in refs and "mult" in refs:
            main = [lab for lab in labels if "/" not in lab and cands[lab].get("demult") is not None]
            region = q.paired.region if q.paired.region in regs else "all"
            if len(main) > 1:
                out["paired"] = paired_stats(S, main, regs[region], q.paired.baseline or main[0],
                                             q.paired.n_boot, q.paired.block_shots, q.paired.seed)
                out["paired"]["region"] = region
        if q.errors.enabled and "gh" in refs and "mult" in refs:
            out["errors"] = run_errors(w, cfg, cands, refs, g, W, regs, logger)
        if q.gate.enabled and "gh" in refs and "mult" in refs:
            out["gate"] = run_gate(cfg, q.gate, g, W, refs, allow_stale, logger)
        w.save_json("metrics.json", out)
        w.path("qc_summary.md").write_text(summary_markdown(out, labels))
        a = out["regions"].get("centre", out["regions"]["all"])
        for lab in labels:
            if "residual_multiples" in a.get(lab, {}):
                log.kv(logger, "residual multiples (centre or all, after mute)", candidate=lab,
                       value=round(a[lab]["residual_multiples"][-1][-1], 4))
        if q.figures:
            make_figures(w, refs, cands, g, W, q, n_edge)


def chain_tables(out: dict, cands: dict) -> dict:
    """Per adapt chain: one row per step (centre region, or all), with the change
    relative to the previous step (the input fs for the first step)."""
    reg = "centre" if "centre" in out["regions"] else "all"
    r = out["regions"][reg]
    tables: dict = {}
    prev: dict = {}
    for lab, c in cands.items():
        if "chain" not in c:
            continue
        t = tables.setdefault(c["chain"], {"region": reg, "rows": []})
        pm = prev.get(c["chain"], r.get("input", {}))
        m, st = r.get(lab, {}), c["step"]
        row = {"label": lab, "index": st["index"], "step": st["step"], "name": st["name"],
               "domain": st["domain"], "seconds": st.get("seconds"),
               "reused": bool(st.get("reused", False))}
        for key in ("residual_multiples", "corr_with_gh", "energy_ratio_to_gh"):
            v, pv = _last(m, key), _last(pm, key)
            row[key] = v
            row[f"delta_{key}"] = None if v is None or pv is None else v - pv
        for key in ("removed_energy_vs_mult", "removed_corr_with_gh", "matched_fidelity"):
            row[key] = _last(m, key)
        t["rows"].append(row)
        prev[c["chain"]] = m
    return tables


def _gate_picks(n_all: int, domain: str, n: int) -> list[int]:
    """Gather indices for the gate: central half for shot / receiver gathers (away from
    the line ends), spread over all gathers for common-offset sections."""
    if domain == "common_offset":
        lo, hi = 0, n_all - 1
    else:
        lo, hi = n_all // 4, (3 * n_all) // 4
    return sorted(set(np.linspace(lo, hi, min(n, n_all)).round().astype(int).tolist()))


def run_gate(cfg, gc, g, W, refs, allow_stale, logger) -> dict:
    """Do-no-harm gate (srme/adapt/gate.py) for every step of every compared adapt chain."""
    res = {}
    for name in cfg.qc.compare:
        if step_of(name) != "adapt":
            continue
        ra = StageReader(cfg, name, allow_stale=allow_stale)
        if not (ra.path / "chain.json").exists():
            continue
        acfg = ra.provenance["config"]["adapt"]
        rt = StageReader(cfg, acfg["target"], allow_stale=allow_stale)
        target = rt.array("data") if step_of(acfg["target"]) == "direct" else rt.array("fs")
        cubes = {"pred": StageReader(cfg, acfg["input"], allow_stale=allow_stale).array("pred")}
        rows = []
        for spec in ra.json("chain.json"):
            p = stepsmod.build_params(spec["step"], spec["params"])
            for a in stepsmod.get(spec["step"]).aux(p):
                if a not in cubes:
                    cubes[a] = StageReader(cfg, a, allow_stale=allow_stale).array("pred")
            zone = dict(spec["zone"], outside="model") if spec.get("zone") else None
            wrap = stepsmod.Wrappers(band=spec.get("band"), zone=zone, protect=spec.get("protect"))
            gs = sorting.gathers(g, spec["domain"])
            picks = _gate_picks(len(gs), spec["domain"], gc.ngathers)
            if cfg.qc.channels is not None:      # subset: only gathers holding those traces
                gs = select_channels(gs, cfg.qc.channels)
                picks = (list(range(len(gs))) if spec["domain"] == "common_offset"
                         else _gate_picks(len(gs), spec["domain"], gc.ngathers))
            S_in = S_out = 0
            acc = gatemod.GainAccumulator(g.dt)

            def jobs():
                for i in picks:
                    ga = gs[i]
                    tm = sorting.trace_meta(g, ga)
                    ctx = stepsmod.Ctx(dt=g.dt, t0=g.t0, offsets=tm["offsets"], src_x=tm["src_x"],
                                       rec_x=tm["rec_x"], domain=spec["domain"], key=ga.key,
                                       aux={k: ga.take(v) for k, v in cubes.items()})
                    yield ga.take(target), ga.take(refs["mult"]), ctx

            out = stepsmod.map_gathers(spec["step"], jobs(), p, wrap, cfg.adapt.workers)
            for i, (m, _, _) in zip(picks, out):
                ga = gs[i]
                Mg = ga.take(refs["mult"])
                fsg, ghg, Wg = ga.take(refs["fs"]), ga.take(refs["gh"]), W[ga.ichan]
                S_in = S_in + gatemod.qc_sums(fsg, ghg, Mg, Mg, Wg)
                S_out = S_out + gatemod.qc_sums(fsg, ghg, Mg, m, Wg)
                acc.add(m, Mg, Wg > 0.5)
            m_in, m_out, gains = gatemod.metrics(S_in), gatemod.metrics(S_out), acc.summary()
            v = gatemod.verdict(m_in, m_out, gains, gc.max_residual_increase, gc.min_e_ratio,
                                gc.gain_tolerance, gc.max_phase_deg)
            rows.append({"index": spec["index"], "step": spec["step"], "name": spec["name"],
                         "domain": spec["domain"], "input": m_in, "output": m_out, **gains, **v})
            log.kv(logger, "gate", stage=name, step=spec["name"], passed=v["pass"],
                   residual=round(m_out["residual"], 3), E_ratio=round(m_out["E_ratio_gh"], 3))
        res[name] = rows
    return res


def paired_stats(S: dict, labels: list[str], shots, baseline: str, n_boot: int = 2000,
                 block: int = 20, seed: int = 0) -> dict:
    """Paired differences candidate - baseline of residual multiples and E(demult)/E(gh)
    over the given shots (all windows / offsets), as ratios of summed energies, with
    95 % moving-block bootstrap intervals; the same resampled shots for every candidate."""
    if baseline not in labels:
        raise ValueError(f"qc.paired.baseline '{baseline}' is not a compared candidate")
    idx = np.asarray(shots)
    e_mult = S["e_mult"][idx, -1, -1]
    e_gh = S["e_gh"][idx, -1, -1]
    res = {lab: S[f"e_{lab}_minus_gh"][idx, -1, -1] for lab in labels}
    ene = {lab: S[f"e_{lab}"][idx, -1, -1] for lab in labels}

    def metrics(lab, sel):
        return (np.sqrt(res[lab][sel].sum() / e_mult[sel].sum()), ene[lab][sel].sum() / e_gh[sel].sum())

    rng = np.random.default_rng(seed)
    n = len(idx)
    boots = [pairmod.block_indices(n, block, rng) for _ in range(n_boot)]
    full = np.arange(n)
    rb, eb = metrics(baseline, full)
    per_shot_res = {lab: np.sqrt(res[lab] / np.where(e_mult > 0, e_mult, np.nan)) for lab in labels}
    rows = []
    for lab in labels:
        if lab == baseline:
            continue
        r, e = metrics(lab, full)
        dr, de = [], []
        for b in boots:
            r1, e1 = metrics(lab, b)
            r0, e0 = metrics(baseline, b)
            dr.append(r1 - r0)
            de.append(e1 - e0)
        ci_r = np.percentile(dr, [2.5, 97.5]).tolist()
        ci_e = np.percentile(de, [2.5, 97.5]).tolist()
        rows.append({"candidate": lab, "residual": float(r), "d_residual": float(r - rb),
                     "ci_residual": ci_r, "sig_residual": bool(ci_r[0] > 0 or ci_r[1] < 0),
                     "E_ratio": float(e), "d_E_ratio": float(e - eb), "ci_E_ratio": ci_e,
                     "sig_E_ratio": bool(ci_e[0] > 0 or ci_e[1] < 0),
                     "shots_better": float(np.nanmean(per_shot_res[lab] < per_shot_res[baseline]))})
    return {"baseline": baseline, "baseline_residual": float(rb), "baseline_E_ratio": float(eb),
            "n_shots": int(n), "n_boot": int(n_boot), "block_shots": int(block), "rows": rows}


def _error_bins(q, g, curve):
    e = q.errors
    if e.time_bins:
        tb = [list(x) for x in e.time_bins]
    else:
        t0 = float(min(pt[1] for pt in curve)) if curve else g.t0
        t1 = g.t0 + g.ns * g.dt
        edges = np.arange(t0, t1 + 1e-9, e.bin_s)
        if edges[-1] < t1 - 1e-6:
            edges = np.append(edges, t1)
        tb = [[round(float(a), 3), round(float(b), 3)] for a, b in zip(edges[:-1], edges[1:])]
    if e.offset_bins:
        ob = [list(x) for x in e.offset_bins]
    else:
        oe = np.linspace(float(np.min(np.abs(g.offsets))), float(np.max(np.abs(g.offsets))),
                         e.n_offset_bins + 1)
        ob = [[float(a), float(b)] for a, b in zip(oe[:-1], oe[1:])]
    return tb, ob


def run_errors(w: StageWriter, cfg, cands, refs, g, W, regs, logger) -> dict:
    """Error-based QC (srme/qc/errors.py), streaming one shot at a time."""
    q = cfg.qc
    runs = [lab for lab in cands if "/" not in lab and cands[lab].get("matched") is not None]
    preds = {}
    for lab in runs:
        pn = cands[lab].get("pred_name")
        if pn and f"raw:{pn}" not in preds:
            preds[f"raw:{pn}"] = cands[lab]["pred"]
    models = {**{lab: cands[lab]["matched"] for lab in runs}, **preds}
    if not models:
        return {}
    tb, ob = _error_bins(q, g, qc_mute_curve(cfg, g))
    tmask = mt.window_masks(g.ns, g.dt, tb + [[g.t0, g.t0 + g.ns * g.dt + 1.0]], g.t0)
    bmask = mt.band_masks(g.offsets, ob + [[0.0, 1e9]])
    focus = {}
    for fc in q.focus:
        ch = [c - 1 for c in fc.channels if 1 <= c <= g.nchan]
        if ch:
            fb = np.zeros((1, g.nchan), bool)
            fb[0, ch] = True
            focus[fc.name] = (mt.window_masks(g.ns, g.dt, [[fc.tmin, fc.tmax]], g.t0), fb)
    S = {m: np.zeros((g.nshot, 6, len(tb) + 1, len(ob) + 1)) for m in models}
    Sf = {m: {f: np.zeros((g.nshot, 6)) for f in focus} for m in models}
    for s in range(g.nshot):                        # streaming: one gather of each array
        mult, gh = np.asarray(refs["mult"][s]), np.asarray(refs["gh"][s])
        for m, cube in models.items():
            M = np.asarray(cube[s])
            S[m][s] = errmod.gather_sums(M, mult, gh, W, tmask, bmask)
            for f, (fm, fb) in focus.items():
                Sf[m][f][s] = errmod.gather_sums(M, mult, gh, W, fm, fb)[:, 0, 0]
    out = {"time_bins": tb, "offset_bins": ob, "models": list(models), "runs": runs,
           "regions": {}, "focus": {}}
    for name, idx in regs.items():
        out["regions"][name] = {m: {k: v.tolist() for k, v in
                                    errmod.metrics(S[m][idx].sum(axis=0)).items()} for m in models}
    for f in focus:
        out["focus"][f] = {m: {k: float(v) for k, v in errmod.metrics(Sf[m][f].sum(axis=0)).items()}
                           for m in models}
    # paired comparison of the runs on the error metrics (whole maps and focus windows)
    region = q.paired.region if q.paired.region in regs else "all"
    pair = q.errors.pair or runs[:2]
    if len(runs) > 1:
        idx = regs[region]
        base = pair[0] if pair[0] in runs else runs[0]
        per = {m: {k: S[m][idx, i, -1, -1] for i, k in enumerate(errmod.KEYS)} for m in runs}
        out["paired"] = {"region": region, **pairmod.bootstrap_diffs(
            per, runs, base, errmod.METRIC_FNS, q.paired.n_boot, q.paired.block_shots, q.paired.seed)}
        out["paired_focus"] = {}
        for f in focus:
            perf = {m: {k: Sf[m][f][:, i] for i, k in enumerate(errmod.KEYS)} for m in runs}
            out["paired_focus"][f] = pairmod.bootstrap_diffs(
                perf, runs, base, errmod.METRIC_FNS, q.paired.n_boot, q.paired.block_shots, q.paired.seed)
        if len(pair) == 2 and all(p_ in runs for p_ in pair):
            ra = np.sqrt(S[pair[0]][idx, 0].sum(0) / np.maximum(S[pair[0]][idx, 5].sum(0), 1e-300))
            rb = np.sqrt(S[pair[1]][idx, 0].sum(0) / np.maximum(S[pair[1]][idx, 5].sum(0), 1e-300))
            out["pair_map"] = {"pair": pair, "d_error_ratio": (rb - ra).tolist()}
    if q.figures:
        error_figures(w, q, g, models, runs, refs, W, out, regs, region, pair)
    for m in models:
        r = out["regions"].get("centre", out["regions"]["all"])[m]
        log.kv(logger, "model error", model=m, error_ratio=round(r["error_ratio"][-1][-1], 4),
               leak_corr=round(r["leak_corr"][-1][-1], 4), ls_gain=round(r["ls_gain"][-1][-1], 4))
    return out


def error_figures(w, q, g, models, runs, refs, W, out, regs, region, pair) -> None:
    """Error panels (common clip per figure) and metric maps / curves."""
    d = w.path("figures")
    d.mkdir(exist_ok=True)
    t = g.t0 + g.dt * np.arange(g.ns)
    if q.shots_to_plot:
        shots = [int(np.flatnonzero(g.shot_fldr == f)[0]) for f in q.shots_to_plot
                 if np.any(g.shot_fldr == f)]
    else:
        shots = sorted({min(g.nshot - 1, 10), g.nshot // 2, max(0, g.nshot - 11)})
    two = len(pair) == 2 and all(p_ in runs for p_ in pair)
    views = [(f"errors_shot_fldr{g.shot_fldr[s]:04d}", lambda a, s=s: np.asarray(a[s], float) * W,
              g.offsets, "offset (m)", f"shot fldr {g.shot_fldr[s]}") for s in shots]
    views += [(f"errors_offset_ch{ch:03d}", lambda a, c=ch - 1: np.asarray(a[:, c], float) * W[c],
               g.shot_x, "source x (m)", f"channel {ch} ({g.offsets[ch - 1]:g} m)")
              for ch in q.errors.channels if 1 <= ch <= g.nchan]
    for stem, sel, x, xl, title in views:
        mult = sel(refs["mult"])
        items = [(f"E {m}", sel(models[m]) - mult) for m in models]
        clip = errmod.common_clip([e for _, e in items], q.clip_percentile)
        clips = {}
        if two:
            ea, eb = dict(items)[f"E {pair[0]}"], dict(items)[f"E {pair[1]}"]
            name = f"|E| difference\n< 0: {pair[0]} better"
            items.append((name, np.abs(ea) - np.abs(eb)))
            clips[name] = errmod.common_clip([items[-1][1]], q.clip_percentile)
        items.insert(0, ("mult (reference)", mult))
        fig.panels(d / f"{stem}.png", items, x, t, clip, xl,
                   f"model error E = M - mult, {title}, muted; one clip for every E panel",
                   dpi=q.dpi, clips=clips)
    for name in ("centre", "all"):
        if name in out["regions"]:
            r = out["regions"][name]
            maps = {m: {k: np.asarray(v)[:-1, :-1] for k, v in r[m].items()} for m in models}
            fig.metric_maps(d / f"errors_maps_{name}.png", maps, out["time_bins"], out["offset_bins"],
                            f"model error metrics per time x offset bin, region {name}", dpi=q.dpi)
            curves = {m: {k: (np.asarray(v)[:-1, -1], np.asarray(v)[-1, :-1]) for k, v in r[m].items()}
                      for m in models}
            tc = [0.5 * (a + b) for a, b in out["time_bins"]]
            oc = [0.5 * (a + b) for a, b in out["offset_bins"]]
            fig.metric_curves(d / f"errors_curves_{name}.png", curves, tc, oc,
                              f"model error metrics, line-averaged, region {name}", dpi=q.dpi)
            break


def _fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def _dfmt(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.3f}"


def _last(m, key):
    v = m.get(key)
    return v[-1][-1] if v is not None else None


def _errors_markdown(er: dict) -> list[str]:
    L = ["", "## Model error E = M_matched − mult (and raw predictions)", "",
         "fs = gh + mult, so P_est − gh = −E: the subtraction error is the model error. "
         "leak corr = corr(E, gh) (> 0: primaries leaked into the model); leak energy = "
         "energy of the projection of E on gh / E(mult); amp ratio = rms(M)/rms(mult); "
         "LS gain = <M,mult>/<mult,mult> (< 1 under-, > 1 over-matching). "
         "All times and offsets below the QC mute; maps in figures/errors_maps_*.png.", ""]
    hdr = ["| region | model | error ratio | leak corr | leak energy | amp ratio | LS gain |",
           "|---|---|---|---|---|---|---|"]
    L += hdr
    for name, r in er["regions"].items():
        for m in er["models"]:
            v = {k: np.asarray(x)[-1, -1] for k, x in r[m].items()}
            L.append(f"| {name} | {m} | {_fmt(float(v['error_ratio']))} | {_dfmt(float(v['leak_corr']))} | "
                     f"{_fmt(float(v['leak_energy']))} | {_fmt(float(v['amp_ratio']))} | {_fmt(float(v['ls_gain']))} |")
    if er.get("focus"):
        L += ["", "Focus cases (all shots):", "",
              "| case | model | error ratio | leak corr | leak energy | amp ratio | LS gain |",
              "|---|---|---|---|---|---|---|"]
        for f, r in er["focus"].items():
            for m in er["models"]:
                v = r[m]
                L.append(f"| {f} | {m} | {_fmt(v['error_ratio'])} | {_dfmt(v['leak_corr'])} | "
                         f"{_fmt(v['leak_energy'])} | {_fmt(v['amp_ratio'])} | {_fmt(v['ls_gain'])} |")
    for title, pr in ([("all bins", er["paired"])] if er.get("paired") else []) + \
            [(f"focus {f}", p) for f, p in (er.get("paired_focus") or {}).items()]:
        L += ["", f"Paired, {title} (vs {pr['baseline']}, {pr['n_shots']} shots, block "
                  f"{pr['block_shots']}; * = 95 % interval excludes 0):", "",
              "| candidate | metric | value | baseline | Δ [95 %] |", "|---|---|---|---|---|"]
        for row in pr["rows"]:
            for k in ("error_ratio", "leak_corr", "leak_energy", "ls_gain"):
                x = row[k]
                L.append(f"| {row['candidate']} | {k} | {_fmt(x['value'])} | {_fmt(x['baseline'])} | "
                         f"{x['diff']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]{' *' if x['significant'] else ''} |")
    pm = er.get("pair_map")
    if pm:
        d = np.asarray(pm["d_error_ratio"])[:-1, :-1]
        L += ["", f"Where each run wins (error ratio {pm['pair'][1]} − {pm['pair'][0]} per bin; "
                  f"> 0: {pm['pair'][0]} better): {pm['pair'][0]} better in {int(np.sum(d > 0))} of "
                  f"{d.size} bins, {pm['pair'][1]} in {int(np.sum(d < 0))}."]
    return L


def summary_markdown(out: dict, labels: list[str]) -> str:
    labels = [lab for lab in labels if "/" not in lab]        # per-step: chain tables below
    L = ["# QC summary", "",
         f"Mute: {'none' if out['mute']['curve'] is None else out['mute']['side'] + ' curve'}, "
         f"taper {out['mute']['taper']} s, same for all datasets. Edge regions: "
         f"{out['edge_shots']} shots each end; {out['cable_side']}.", "",
         "Residual multiples = rms(demult − gh)/rms(mult); corr / energy ratio vs gh; "
         "fidelity = corr(·, mult). All windows and offsets unless stated.", "",
         "## By region", "",
         "| region | candidate | residual mult. | corr gh | E ratio gh | matched fid. | pred fid. |",
         "|---|---|---|---|---|---|---|"]
    for name, r in out["regions"].items():
        for lab in labels:
            m = r.get(lab, {})
            L.append(f"| {name} | {lab} | {_fmt(_last(m, 'residual_multiples'))} | "
                     f"{_fmt(_last(m, 'corr_with_gh'))} | {_fmt(_last(m, 'energy_ratio_to_gh'))} | "
                     f"{_fmt(_last(m, 'matched_fidelity'))} | {_fmt(_last(m, 'pred_fidelity'))} |")
    if "input" in out["regions"]["all"]:
        L.append(f"| all | input (fs) | {_fmt(_last(out['regions']['all']['input'], 'residual_multiples'))}"
                 f" | | | | |")
    r = out["regions"].get("centre", out["regions"]["all"])
    for lab in labels:
        m = r.get(lab, {})
        if "residual_multiples" not in m:
            continue
        L += ["", f"## {lab}: residual multiples by window × offset band "
                  f"({'centre' if 'centre' in out['regions'] else 'all'})", "",
              "| window | " + " | ".join(out["offset_bands"]) + " |",
              "|---|" + "---|" * len(out["offset_bands"])]
        for i, wl in enumerate(out["windows"]):
            L.append(f"| {wl} | " + " | ".join(_fmt(v) for v in m["residual_multiples"][i]) + " |")
        L += ["", "Energy ratio demult/gh (all offsets): " + "; ".join(
            f"{wl}: {_fmt(m['energy_ratio_to_gh'][i][-1])}" for i, wl in enumerate(out["windows"]))]
    for chain, t in (out.get("chains") or {}).items():
        L += ["", f"## Adapt chain {chain}: per step (region {t['region']})", "",
              "Δ = change from the previous step (the input fs for step 0); removed = "
              "matched_k − matched_(k−1): energy vs mult, corr with gh (primary damage of "
              "that step).", "",
              "| # | step | name | domain | residual mult. | Δ | corr gh | Δ | E ratio gh | Δ | "
              "removed E/E(mult) | corr(removed, gh) | matched fid. | time (s) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for row in t["rows"]:
            sec = "reused" if row["reused"] else (f"{row['seconds']:.1f}" if row["seconds"] is not None
                                                  else "n/a")
            L.append(f"| {row['index']} | {row['step']} | {row['name']} | {row['domain']} | "
                     f"{_fmt(row['residual_multiples'])} | {_dfmt(row['delta_residual_multiples'])} | "
                     f"{_fmt(row['corr_with_gh'])} | {_dfmt(row['delta_corr_with_gh'])} | "
                     f"{_fmt(row['energy_ratio_to_gh'])} | {_dfmt(row['delta_energy_ratio_to_gh'])} | "
                     f"{_fmt(row['removed_energy_vs_mult'])} | {_fmt(row['removed_corr_with_gh'])} | "
                     f"{_fmt(row['matched_fidelity'])} | {sec} |")
    er = out.get("errors")
    if er:
        L += _errors_markdown(er)
    pr = out.get("paired")
    if pr:
        L += ["", f"## Paired comparison with {pr['baseline']} (region {pr['region']}, "
                  f"{pr['n_shots']} shots)", "",
              f"Differences candidate − baseline on the same shots; 95 % intervals from a "
              f"moving-block bootstrap ({pr['n_boot']} resamples, blocks of {pr['block_shots']} "
              f"shots, because neighbouring shots share multiples). * = interval excludes 0. "
              f"Baseline: residual {pr['baseline_residual']:.3f}, E/gh {pr['baseline_E_ratio']:.3f}.", "",
              "| candidate | residual | Δ residual [95 %] | E/gh | Δ E/gh [95 %] | shots better |",
              "|---|---|---|---|---|---|"]
        for r in pr["rows"]:
            L.append(f"| {r['candidate']} | {r['residual']:.3f} | {r['d_residual']:+.3f} "
                     f"[{r['ci_residual'][0]:+.3f}, {r['ci_residual'][1]:+.3f}]"
                     f"{' *' if r['sig_residual'] else ''} | {r['E_ratio']:.3f} | {r['d_E_ratio']:+.3f} "
                     f"[{r['ci_E_ratio'][0]:+.3f}, {r['ci_E_ratio'][1]:+.3f}]"
                     f"{' *' if r['sig_E_ratio'] else ''} | {100 * r['shots_better']:.0f} % |")
    for stage, rows in (out.get("gate") or {}).items():
        L += ["", f"## Do-no-harm gate: {stage} (each step with the TRUE multiples as model)", "",
              "The answer is already exact at the input; a safe step leaves it unchanged. "
              "|gain| and phase: effective gain of the step (5 / 50 / 95 %).", "",
              "| # | step | name | domain | residual | E/gh | |gain| 5/50/95 % | phase 5/50/95 % (deg) | gate |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            gq, pq = r["gain_abs_q"], r["phase_deg_q"]
            verdict = ("PASS" if r["pass"] else "**FAIL**: " + "; ".join(r["fails"])) + \
                ("".join(f" ({n})" for n in r.get("notes", [])))
            L.append(f"| {r['index']} | {r['step']} | {r['name']} | {r['domain']} | "
                     f"{_fmt(r['output']['residual'])} | {_fmt(r['output']['E_ratio_gh'])} | "
                     f"{gq[0]:.2f} / {gq[2]:.2f} / {gq[4]:.2f} | {pq[0]:.0f} / {pq[2]:.0f} / {pq[4]:.0f} | "
                     f"{verdict} |")
    if out.get("focus"):
        L += ["", "## Focus cases (region: all)", "",
              "| case | candidate | residual mult. | corr gh | E ratio gh |", "|---|---|---|---|---|"]
        for name, f in out["focus"].items():
            for lab in labels:
                m = f["all"].get(lab, {})
                if "residual_multiples" in m:
                    L.append(f"| {name} (ch {f['channels']}, {f['window_s'][0]}–{f['window_s'][1]} s)"
                             f" | {lab} | {_fmt(m['residual_multiples'][0][0])} | "
                             f"{_fmt(m['corr_with_gh'][0][0])} | {_fmt(m['energy_ratio_to_gh'][0][0])} |")
    return "\n".join(L) + "\n"


def _panels(get, cands):
    items = [(k, get(k)) for k in ("fs", "mult", "gh") if get(k) is not None]
    first = next(iter(cands))
    if cands[first].get("pred") is not None:
        items.insert(1, (f"pred ({first})", get(("pred", first))))
    for lab in cands:
        if lab != first and cands[lab].get("pred") is not None and cands[lab].get("demult") is None:
            items.append((f"pred {lab}", get(("pred", lab))))
        if cands[lab].get("matched") is not None:
            items.append((f"matched {lab}", get(("matched", lab))))
        if cands[lab].get("demult") is None:
            continue
        items.append((f"demult {lab}", get(("demult", lab))))
        if get("gh") is not None:
            items.append((f"demult − gh {lab}", get(("demult", lab)) - get("gh")))
    return items


def _chain_panels(get, cands, chain):
    items = [("fs", get("fs"))]
    for lab, c in cands.items():
        if c.get("chain") != chain:
            continue
        st = c["step"]
        items.append((f"{st['index']} {st['name']}: demult", get(("demult", lab))))
        items.append((f"{st['index']} removed", get(("removed", lab))))
    return items


def make_figures(w: StageWriter, refs, cands, g: geo.Geometry, W, q, n_edge: int) -> None:
    out = w.path("figures")
    out.mkdir(exist_ok=True)
    t = g.t0 + g.dt * np.arange(g.ns)
    chains = list(dict.fromkeys(c["chain"] for c in cands.values() if "chain" in c))
    allc, cands = cands, {k: v for k, v in cands.items() if "chain" not in v}

    def getter(sel, cc=None):
        cc = cands if cc is None else cc

        def get(k):
            if isinstance(k, tuple):
                kind, lab = k
                a = cc[lab].get(kind)
            else:
                a = refs.get(k)
            return None if a is None else sel(a)
        return get

    def chain_figures(sel, stem, x, xlabel, title):
        get = getter(sel, allc)
        for ch in chains:
            items = _chain_panels(get, allc, ch)
            fig.panels(out / f"chain_{ch.replace('@', '_')}_{stem}.png", items, x, t,
                       fig.common_clip([items[0][1]], q.clip_percentile), xlabel,
                       f"{ch} step by step — {title}", dpi=q.dpi)

    if q.shots_to_plot:
        shots = [int(np.flatnonzero(g.shot_fldr == f)[0]) for f in q.shots_to_plot
                 if np.any(g.shot_fldr == f)]
    else:
        shots = sorted({min(g.nshot - 1, 10), g.nshot // 2, max(0, g.nshot - 11)})
    for s in shots:
        items = _panels(getter(lambda a, s=s: np.asarray(a[s], float) * W), cands)
        fig.panels(out / f"shot_fldr{g.shot_fldr[s]:04d}.png", items, g.offsets, t,
                   fig.common_clip([items[0][1]], q.clip_percentile), "offset (m)",
                   f"shot fldr {g.shot_fldr[s]} (sx {g.shot_x[s]:g} m), muted", dpi=q.dpi)
        chain_figures(lambda a, s=s: np.asarray(a[s], float) * W, f"shot_fldr{g.shot_fldr[s]:04d}",
                      g.offsets, "offset (m)", f"shot fldr {g.shot_fldr[s]}, muted")
    for ch in q.channels_to_plot or auto_channels(g.nchan):
        if not 1 <= ch <= g.nchan:
            continue
        c = ch - 1
        items = _panels(getter(lambda a, c=c: np.asarray(a[:, c], float) * W[c]), cands)
        fig.panels(out / f"offset_ch{ch:03d}.png", items, g.shot_x, t,
                   fig.common_clip([items[0][1]], q.clip_percentile), "source x (m)",
                   f"common offset, channel {ch} ({g.offsets[c]:g} m), muted", dpi=q.dpi)
        chain_figures(lambda a, c=c: np.asarray(a[:, c], float) * W[c], f"offset_ch{ch:03d}",
                      g.shot_x, "source x (m)", f"channel {ch}, muted")
    for fc in q.focus:
        ch = [c for c in fc.channels if 1 <= c <= g.nchan]
        if not ch:
            continue
        c = ch[0] - 1
        items = _panels(getter(lambda a, c=c: np.asarray(a[:, c], float) * W[c]), cands)
        lo = fc.plot_tmin if fc.plot_tmin is not None else fc.tmin - 0.2
        hi = fc.plot_tmax if fc.plot_tmax is not None else fc.tmax + 0.2
        sel = (t >= lo) & (t <= hi)
        fig.panels(out / f"focus_{fc.name}.png", items, g.shot_x, t,
                   fig.common_clip([items[0][1][:, sel]], q.clip_percentile), "source x (m)",
                   f"{fc.name}: channel {ch[0]}, window {fc.tmin}–{fc.tmax} s", tlim=(lo, hi),
                   dpi=q.dpi)
    step = max(1, g.nshot // max(1, q.spectra_max_shots))
    spec_items = [(n, d) for n, d in _panels(getter(lambda a: np.asarray(a[::step], float) * W[None]),
                                             cands) if "−" not in n]
    fig.spectra(out / "spectra.png", spec_items, g.dt, "average amplitude spectra (muted)")
    ps = json.loads(w.path("metrics.json").read_text())["per_shot"]
    curves = [(lab, np.asarray(ps[lab]["residual_multiples"], float))
              for lab in allc if "residual_multiples" in ps.get(lab, {})]
    if curves:
        edges = (g.shot_x[n_edge], g.shot_x[-n_edge - 1]) if g.nshot > 2 * n_edge and n_edge > 0 else None
        fig.per_shot(out / "residual_per_shot.png", g.shot_x, curves,
                     "rms(demult − gh)/rms(mult)", "residual multiples per shot (muted)", edges,
                     dpi=q.dpi)
