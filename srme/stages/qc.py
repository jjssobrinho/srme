"""Stage 5 — qc: metrics and figures on whatever stage outputs exist.

Reads (all optional except ingest): ``ingest/`` fs, gh, mult; ``predict/`` pred,
p0; ``adapt/`` matched, demult. The SAME mute (above the first water-bottom
multiple, see srme.qc.mute) is applied to every dataset before any metric or
figure.

Outputs (``<run>/qc/``):

* ``metrics.json``   per region (all / centre / left_edge / right_edge) x time
                     window x offset band: residual multiples, corr and energy
                     ratio vs gh for each demultiple candidate (demult, p0),
                     prediction fidelity (matched/pred vs mult); focus cases;
                     per-shot residual curves.
* ``qc_summary.md``  the main numbers as tables.
* ``figures/``       shot gathers and common-offset sections (fs | pred | matched |
                     mult | demult | gh | demult - gh) with a common clip, focus
                     zooms, average spectra, residual vs shot.
"""

from __future__ import annotations

import numpy as np

from .. import config as cfgmod
from .. import geometry as geo
from .. import log
from ..qc import figures as fig
from ..qc import metrics as mt
from ..qc import mute as mutemod
from ..store import StageMissingError, StageReader, StageWriter

STAGE = "qc"
PANEL_ORDER = ["fs", "pred", "matched", "mult", "demult", "p0", "gh", "demult-gh"]


def _optional(cfg, stage, allow_stale=False):
    try:
        return StageReader(cfg, stage, allow_stale=allow_stale)
    except StageMissingError:
        return None


def load_datasets(cfg, allow_stale: bool = False) -> tuple[dict, list[StageReader]]:
    ri = StageReader(cfg, "ingest", allow_stale=allow_stale)
    ds = {k: ri.array(k) for k in ("fs", "gh", "mult") if (ri.path / f"{k}.npy").exists()}
    used = [ri]
    for stage, names in (("predict", ("pred", "p0")), ("adapt", ("matched", "demult"))):
        r = _optional(cfg, stage, allow_stale)
        if r is None:
            continue
        used.append(r)
        for n in names:
            if (r.path / f"{n}.npy").exists():
                ds[n] = r.array(n)
    return ds, used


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


def accumulate(ds: dict, W: np.ndarray, tmask: np.ndarray, bmask: np.ndarray,
               cands: list[str]) -> dict[str, np.ndarray]:
    """Per-shot sums [nshot, nwin, nband] of energies and cross products of muted data."""
    nshot = ds["fs"].shape[0]
    shape = (nshot, tmask.shape[0], bmask.shape[0])
    S: dict[str, np.ndarray] = {}

    def add(key, s, a, b):
        S.setdefault(key, np.zeros(shape))[s] = mt.gather_sums(a, b, tmask, bmask)

    for s in range(nshot):
        g = {k: np.asarray(v[s], np.float64) * W for k, v in ds.items()}
        for k in ("fs", "gh", "mult", "pred", "matched"):
            if k in g:
                add(f"e_{k}", s, g[k], g[k])
        if "gh" in g:
            r = g["fs"] - g["gh"]
            add("e_fs_minus_gh", s, r, r)
        if "mult" in g:
            for p in ("pred", "matched"):
                if p in g:
                    add(f"x_{p}_mult", s, g[p], g["mult"])
        for d in cands:
            add(f"e_{d}", s, g[d], g[d])
            if "gh" in g:
                r = g[d] - g["gh"]
                add(f"e_{d}_minus_gh", s, r, r)
                add(f"x_{d}_gh", s, g[d], g["gh"])
    return S


def run(cfg: cfgmod.Config, force: bool = False, allow_stale: bool = False) -> None:
    logger = log.get(STAGE)
    q = cfg.qc
    ds, used = load_datasets(cfg, allow_stale)
    with StageWriter(cfg, STAGE, force=force) as w:
        for u in used:
            w.add_upstream(u)
        g = geo.Geometry.from_dict(used[0].json("geometry.json"))
        W = mutemod.weights(g.offsets, g.ns, g.dt, q.mute_curve, q.mute_taper, q.mute_side, g.t0)
        win_list = [list(x) for x in q.windows] + [[g.t0, g.t0 + g.ns * g.dt + 1.0]]
        win_labels = [f"{a:g}-{b:g}s" for a, b in q.windows] + ["all"]
        band_list = [list(x) for x in q.offset_bands] + [[0.0, 1e9]]
        band_labels = [f"{a:g}-{b:g}m" for a, b in q.offset_bands] + ["all"]
        tmask = mt.window_masks(g.ns, g.dt, win_list, g.t0)
        bmask = mt.band_masks(g.offsets, band_list)
        cands = [k for k in ("demult", "p0") if k in ds]
        log.kv(logger, "datasets", available=sorted(ds), candidates=cands)
        if "gh" not in ds or "mult" not in ds:
            logger.warning("references gh/mult missing: only prediction-free metrics available")

        S = accumulate(ds, W, tmask, bmask, cands)
        n_edge = edge_width(g, q.edge_shots)
        regs = regions(g.nshot, n_edge)
        out = {"mute": {"curve": q.mute_curve, "taper": q.mute_taper, "side": q.mute_side},
               "edge_shots": n_edge,
               "cable_side": "left (receivers at x < sx): left_edge has bounce points "
                             "before the first shot" if g.cable_side < 0 else "right",
               "windows": win_labels, "offset_bands": band_labels,
               "regions": {name: {"shots": [int(idx[0]), int(idx[-1])], "n": int(len(idx)),
                                  **mt.summarize({k: v[idx].sum(axis=0) for k, v in S.items()},
                                                 cands)}
                           for name, idx in regs.items()}}
        # per-shot curves (all windows, all bands)
        per_shot = {k: v[:, -1, -1] for k, v in S.items()}
        out["per_shot"] = {"shot_x": g.shot_x.tolist(),
                           **{name: vals for name, vals in mt.summarize(per_shot, cands).items()}}

        # focus cases (same mute, chosen channels and window)
        out["focus"] = {}
        for fc in q.focus:
            ch = [c - 1 for c in fc.channels if 1 <= c <= g.nchan]
            if not ch:
                continue
            tm = mt.window_masks(g.ns, g.dt, [[fc.tmin, fc.tmax]], g.t0)
            bm = np.zeros((1, g.nchan), bool)
            bm[0, ch] = True
            Sf = accumulate(ds, W, tm, bm, cands)
            out["focus"][fc.name] = {"channels": fc.channels, "window_s": [fc.tmin, fc.tmax],
                                     **{name: mt.summarize({k: v[idx].sum(axis=0)
                                                            for k, v in Sf.items()}, cands)
                                        for name, idx in regs.items()}}
        w.save_json("metrics.json", out)
        w.path("qc_summary.md").write_text(summary_markdown(out, cands))
        a = out["regions"]["all"]
        if "demult" in a:
            log.kv(logger, "residual multiples (all, after mute)",
                   demult=round(a["demult"]["residual_multiples"][-1][-1], 4),
                   corr_gh=round(a["demult"]["corr_with_gh"][-1][-1], 4))
        if q.figures:
            make_figures(w, ds, g, W, q, cands, n_edge)


def _fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def summary_markdown(out: dict, cands: list[str]) -> str:
    L = ["# QC summary", "",
         f"Mute: {out['mute']['side']} curve, taper {out['mute']['taper']} s, applied to all datasets.",
         f"Edge regions: {out['edge_shots']} shots at each end; cable side: {out['cable_side']}.",
         "", "Residual multiples = rms(demult − gh)/rms(mult); corr/energy ratio vs gh; "
         "fidelity = corr(matched, mult).", ""]
    for c in cands:
        L += [f"## {c}: by region (all windows, all offsets)", "",
              "| region | shots | residual mult. | corr gh | E ratio gh | input residual |",
              "|---|---|---|---|---|---|"]
        for name, r in out["regions"].items():
            if c not in r:
                continue
            L.append(f"| {name} | {r['shots'][0]}–{r['shots'][1]} | "
                     f"{_fmt(r[c]['residual_multiples'][-1][-1])} | "
                     f"{_fmt(r[c]['corr_with_gh'][-1][-1])} | "
                     f"{_fmt(r[c]['energy_ratio_to_gh'][-1][-1])} | "
                     f"{_fmt(r.get('input', {}).get('residual_multiples', [[None]])[-1][-1])} |")
        r = out["regions"].get("centre", out["regions"]["all"])
        L += ["", f"## {c}: centre, by time window × offset band (residual multiples)", "",
              "| window | " + " | ".join(out["offset_bands"]) + " |",
              "|---|" + "---|" * len(out["offset_bands"])]
        for i, wl in enumerate(out["windows"]):
            L.append(f"| {wl} | " + " | ".join(_fmt(v) for v in r[c]["residual_multiples"][i]) + " |")
        L.append("")
    for p in ("matched", "pred"):
        key = f"{p}_fidelity"
        if key in out["regions"]["all"]:
            L.append(f"- {p} fidelity corr(·, mult), all: "
                     f"{_fmt(out['regions']['all'][key]['corr_with_mult'][-1][-1])}")
    if out.get("focus"):
        L += ["", "## Focus cases (region: all)", "",
              "| case | candidate | residual mult. | corr gh | E ratio gh |", "|---|---|---|---|---|"]
        for name, f in out["focus"].items():
            for c in cands:
                if c in f["all"]:
                    m = f["all"][c]
                    L.append(f"| {name} (ch {f['channels']}, {f['window_s'][0]}–{f['window_s'][1]} s) "
                             f"| {c} | {_fmt(m['residual_multiples'][0][0])} | "
                             f"{_fmt(m['corr_with_gh'][0][0])} | {_fmt(m['energy_ratio_to_gh'][0][0])} |")
    return "\n".join(L) + "\n"


def _panel_items(get, cands):
    items = []
    for name in PANEL_ORDER:
        if name == "demult-gh":
            if "demult" in cands and get("gh") is not None:
                items.append(("demult − gh", get("demult") - get("gh")))
        elif get(name) is not None:
            items.append((name, get(name)))
    return items


def make_figures(w: StageWriter, ds, g: geo.Geometry, W, q, cands, n_edge: int) -> None:
    out = w.path("figures")
    out.mkdir()
    t = g.t0 + g.dt * np.arange(g.ns)
    # shot gathers
    if q.shots_to_plot:
        shots = [int(np.flatnonzero(g.shot_fldr == f)[0]) for f in q.shots_to_plot
                 if np.any(g.shot_fldr == f)]
    else:
        shots = sorted({min(g.nshot - 1, 10), g.nshot // 2, max(0, g.nshot - 11)})
    for s in shots:
        get = lambda k, s=s: (np.asarray(ds[k][s], float) * W) if k in ds else None
        items = _panel_items(get, cands)
        fig.panels(out / f"shot_fldr{g.shot_fldr[s]:04d}.png", items, g.offsets, t,
                   fig.common_clip([items[0][1]], q.clip_percentile), "offset (m)",
                   f"shot fldr {g.shot_fldr[s]} (sx {g.shot_x[s]:g} m), muted", dpi=q.dpi)
    # common-offset sections
    for ch in q.channels_to_plot:
        if not 1 <= ch <= g.nchan:
            continue
        get = lambda k, c=ch - 1: (np.asarray(ds[k][:, c], float) * W[c]) if k in ds else None
        items = _panel_items(get, cands)
        fig.panels(out / f"offset_ch{ch:03d}.png", items, g.shot_x, t,
                   fig.common_clip([items[0][1]], q.clip_percentile), "source x (m)",
                   f"common offset, channel {ch} ({g.offsets[ch - 1]:g} m), muted", dpi=q.dpi)
    # focus zooms (common-offset)
    for fc in q.focus:
        ch = [c for c in fc.channels if 1 <= c <= g.nchan]
        if not ch:
            continue
        c = ch[0] - 1
        get = lambda k, c=c: (np.asarray(ds[k][:, c], float) * W[c]) if k in ds else None
        items = _panel_items(get, cands)
        lo = fc.plot_tmin if fc.plot_tmin is not None else fc.tmin - 0.2
        hi = fc.plot_tmax if fc.plot_tmax is not None else fc.tmax + 0.2
        sel = (t >= lo) & (t <= hi)
        clip = fig.common_clip([items[0][1][:, sel]], q.clip_percentile)
        fig.panels(out / f"focus_{fc.name}.png", items, g.shot_x, t, clip, "source x (m)",
                   f"{fc.name}: channel {ch[0]}, window {fc.tmin}–{fc.tmax} s", tlim=(lo, hi),
                   dpi=q.dpi)
    # average spectra over a subset of shots
    step = max(1, g.nshot // max(1, q.spectra_max_shots))
    get = lambda k: (np.asarray(ds[k][::step], float) * W[None]) if k in ds else None
    fig.spectra(out / "spectra.png", _panel_items(get, cands), g.dt,
                "average amplitude spectra (muted)")
    # per-shot residual curves
    m = w.path("metrics.json")
    import json
    ps = json.loads(m.read_text())["per_shot"]
    curves = [(f"{c} residual mult.", np.asarray(ps[c]["residual_multiples"], float))
              for c in cands if c in ps]
    if curves:
        e = n_edge
        edges = (g.shot_x[e], g.shot_x[-e - 1]) if g.nshot > 2 * e and e > 0 else None
        fig.per_shot(out / "residual_per_shot.png", g.shot_x, curves,
                     "rms(demult − gh)/rms(mult)", "residual multiples per shot (muted)", edges,
                     dpi=q.dpi)
