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

Outputs: ``metrics.json`` (per region x window x band and per candidate: residual
multiples, corr / energy ratio vs gh, fidelity of matched and pred vs mult; focus
cases; per-shot curves), ``qc_summary.md``, ``figures/``.
"""

from __future__ import annotations

import json

import numpy as np

from .. import config as cfgmod
from .. import geometry as geo
from .. import log
from ..qc import figures as fig
from ..qc import metrics as mt
from ..qc import mute as mutemod
from ..store import StageReader, StageWriter, step_of
from .common import find_upstream, geometry, out_name, qc_mute_curve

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
                       "pred": rp.array("pred") if rp is not None else None}
        if rp is not None and (rp.path / "p0.npy").exists() and f"{pred_name}:p0" not in cands:
            cands[f"{pred_name}:p0"] = {"demult": rp.array("p0"), "matched": None, "pred": None}
        ing = ing or find_upstream(cfg, ra, "ingest", allow_stale)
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
    return S


def summarize(S: dict, labels: list[str]) -> dict:
    out = {}
    if "e_fs_minus_gh" in S and "e_mult" in S:
        out["input"] = {"residual_multiples": mt.rms_ratio(S["e_fs_minus_gh"], S["e_mult"]).tolist()}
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
        w.save_json("metrics.json", out)
        w.path("qc_summary.md").write_text(summary_markdown(out, labels))
        a = out["regions"].get("centre", out["regions"]["all"])
        for lab in labels:
            if "residual_multiples" in a.get(lab, {}):
                log.kv(logger, "residual multiples (centre or all, after mute)", candidate=lab,
                       value=round(a[lab]["residual_multiples"][-1][-1], 4))
        if q.figures:
            make_figures(w, refs, cands, g, W, q, n_edge)


def _fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def _last(m, key):
    v = m.get(key)
    return v[-1][-1] if v is not None else None


def summary_markdown(out: dict, labels: list[str]) -> str:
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


def make_figures(w: StageWriter, refs, cands, g: geo.Geometry, W, q, n_edge: int) -> None:
    out = w.path("figures")
    out.mkdir()
    t = g.t0 + g.dt * np.arange(g.ns)

    def getter(sel):
        def get(k):
            if isinstance(k, tuple):
                kind, lab = k
                a = cands[lab].get(kind)
            else:
                a = refs.get(k)
            return None if a is None else sel(a)
        return get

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
    for ch in q.channels_to_plot or auto_channels(g.nchan):
        if not 1 <= ch <= g.nchan:
            continue
        c = ch - 1
        items = _panels(getter(lambda a, c=c: np.asarray(a[:, c], float) * W[c]), cands)
        fig.panels(out / f"offset_ch{ch:03d}.png", items, g.shot_x, t,
                   fig.common_clip([items[0][1]], q.clip_percentile), "source x (m)",
                   f"common offset, channel {ch} ({g.offsets[c]:g} m), muted", dpi=q.dpi)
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
              for lab in cands if "residual_multiples" in ps.get(lab, {})]
    if curves:
        edges = (g.shot_x[n_edge], g.shot_x[-n_edge - 1]) if g.nshot > 2 * n_edge and n_edge > 0 else None
        fig.per_shot(out / "residual_per_shot.png", g.shot_x, curves,
                     "rms(demult − gh)/rms(mult)", "residual multiples per shot (muted)", edges,
                     dpi=q.dpi)
