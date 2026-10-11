"""Step ``predict`` — surface-related multiple prediction M = P A P (or iterative).

Inputs: ``datamatrix`` (P_f, its grid and the map to the acquisition traces) and
``operator`` (A, optional A_far for the anti-alias offset blend); the ingest found
upstream (geometry, headers, and ``mult`` for the diagnostic only).

Outputs:
* ``pred.npy``        float32 [shot, channel, time] on the acquisition traces (input of adapt)
* ``pred_full.npy``   the same on the full offset axis 0 .. max (acquisition step)
* ``prediction.su``   ``pred`` with the original fs headers
* ``p0.npy``          (iterative) multiple-free estimate on the acquisition traces
* ``M_f.npy``         (save_matrix) predicted data matrix
* ``prediction_qc.json``  convergence; per-frequency fit to ``mult`` when available
  (with ``order: 2`` the output is the higher-order term P A P A P, meant as an extra
  adapt regressor, so the fit to ``mult`` is only indicative)
* ``mcg.npy`` / ``mcg.json`` / ``mcg.su``  (only if ``predict.mcg`` lists traces)
  Multiple Contribution Gathers of the selected output traces (see srme.predict.mcg)
"""

from __future__ import annotations

import numpy as np

from .. import config as cfgmod
from .. import log, spectral
from ..precond import datamatrix as dm
from ..io import su
from ..predict import aperture as apmod
from ..predict import series
from ..predict import operator as opmod
from ..predict import mcg as mcgmod
from ..predict import srme
from ..store import StageReader, StageWriter
from .common import (find_upstream, geometry, out_name, qc_mute_curve, time_window_weights,
                     write_su_product)

STEP = "predict"
SHOT_BLOCK = 50          # shots per inverse-FFT block (bounded memory)


def gathers_to_time(G: np.ndarray, nfft: int, ns: int, bins, t0: float, dt: float,
                    v25: float | None = None, block: int = SHOT_BLOCK) -> np.ndarray:
    """Spectra [shot, offset, freq] -> float32 traces [shot, offset, ns], optionally with
    the 2.5D correction, ``block`` shots at a time: the float64 / complex128 work arrays
    are sized by the block, not the line (every operation is along the time axis)."""
    out = np.empty(G.shape[:-1] + (ns,), np.float32)
    for s0 in range(0, G.shape[0], block):
        x = spectral.to_time(G[s0:s0 + block], nfft, ns, bins, t0, dt)
        if v25 is not None:
            x = opmod.correction_25d(x, dt, v25, t0, nfft)
        out[s0:s0 + block] = x
    return out


def fit_to_reference(pred: np.ndarray, ref: np.ndarray, dt: float, tmin: float,
                     nfft: int, bins: np.ndarray, freqs: np.ndarray) -> dict:
    """Per-frequency complex LS scalar a(f) with ref ~ a(f) * pred after a top mute at
    ``tmin``; plus global correlation and scalar in time."""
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


def run(cfg: cfgmod.Config, force: bool = False, allow_stale: bool = False,
        variant: str | None = None) -> None:
    logger = log.get(STEP)
    c = cfg.predict
    upd = StageReader(cfg, c.input, allow_stale=allow_stale)
    upo = StageReader(cfg, c.operator, allow_stale=allow_stale)
    upl = StageReader(cfg, c.left, allow_stale=allow_stale) if c.left else None
    ing = find_upstream(cfg, upd, "ingest", allow_stale)
    with StageWriter(cfg, out_name(STEP, variant), force=force) as w:
        for r in (upd, upo, ing, upl):
            if r is not None:
                w.add_upstream(r)
        g = geometry(ing)
        dmeta = upd.json("datamatrix.json")
        ometa = upo.json("operator.json")
        if ometa.get("inner_nodes") != len(dmeta["shot_grid"]) or \
                abs(ometa.get("inner_dx", dmeta["dx"]) - dmeta["dx"]) > 1e-9:
            raise ValueError(f"operator '{c.operator}' was built for a different data matrix "
                             f"(inner grid) than '{c.input}'")
        if c.iterations > 0 and dmeta.get("offset_step", 1) > 1:
            raise ValueError("iterative SRME on a regridded data matrix is not supported yet")
        nfft, bins = dmeta["nfft"], np.asarray(dmeta["freq_bins"])
        freqs = np.asarray(dmeta["freqs"])
        shot_grid = np.asarray(dmeta["shot_grid"])
        orig_cols = np.asarray(dmeta["orig_shot_index"])
        step = dmeta["offset_step"]
        nfull = dmeta["nfull_orig"]
        j0 = nfull - g.nchan
        inner = srme.Inner.from_shots(shot_grid, dmeta["dx"]).with_edge_taper(c.edge_taper)
        A = np.asarray(upo.array("A"))
        if (upo.path / "A_far.npy").exists():
            h1, h2 = ometa["antialias_offsets"]
            A = srme.Blend(A, np.asarray(upo.array("A_far")),
                           srme.offset_weights(dmeta["ngrid"], shot_grid, dmeta["dx"], h1, h2))

        offs_j = np.arange(nfull)
        offs_dm = step * offs_j
        sg_orig = shot_grid[orig_cols]

        def extract(X):
            return np.moveaxis(dm.extract_gathers(X, sg_orig, offs_dm, dmeta["cable_side"],
                                                  columns=orig_cols), 0, -1)

        qc: dict = {}
        P_mm = upd.array("P_f")
        nf = P_mm.shape[0]
        L_mm = None
        if upl is not None:
            lmeta = upl.json("datamatrix.json")
            for key in ("shot_grid", "dx", "ngrid", "nfft", "freq_bins", "grid_origin"):
                if lmeta[key] != dmeta[key]:
                    raise ValueError(f"predict.left '{c.left}' differs from '{c.input}' in {key}")
            L_mm = upl.array("P_f")
            qc["left"] = c.left
        Mg = np.zeros((g.nshot, nfull, nf), dtype=np.complex64)
        qc.update({"operator": c.operator, "datamatrix": c.input, "edge_taper_m": c.edge_taper,
                   "order": c.order})
        M_mm = (w.create_array("M_f", P_mm.shape, np.complex64, {"axes": ["freq", "grid_node", "shot"]})
                if c.save_matrix else None)
        p0g = None
        ap = c.aperture
        if ap.half_width is not None:
            # output traces only: every acquisition shot x every full offset
            so = np.repeat(np.arange(g.nshot), nfull)
            jj = np.tile(offs_dm, g.nshot)
            cols = orig_cols[so]
            rows = shot_grid[cols] + dmeta["cable_side"] * jj
            ok = (rows >= 0) & (rows < dmeta["ngrid"])
            Mp = np.zeros((len(rows), nf), np.complex128)
            Mp[ok] = apmod.predict_traces(P_mm, A, inner, rows[ok], cols[ok], dmeta["grid_origin"],
                                          dmeta["dx"], ap.half_width, ap.taper, c.freq_block,
                                          L=L_mm)
            Mg[:] = Mp.reshape(g.nshot, nfull, nf)
            qc["aperture"] = {"half_width": ap.half_width, "taper": ap.taper}
            log.kv(logger, "aperture prediction done", traces=int(ok.sum()), nfreq=nf,
                   half_width=ap.half_width, taper=ap.taper)
        elif c.order == 2 or c.series_terms > 1:
            # N-term series (order 2 = the second term alone), streamed over frequency
            # blocks; each term cut to the record length before the next product
            N = 2 if c.order == 2 else c.series_terms
            signs = [0, 1] if c.order == 2 else series.partial_sum_signs(N)
            wshot = None
            if c.series_edge_damping is not None:
                sd = c.series_edge_damping
                wshot = series.edge_weights(g.shot_x, float(g.shot_x.min()), float(g.shot_x.max()),
                                            sd.length, sd.value)
                qc["series_edge_damping"] = {"length": sd.length, "value": sd.value}
            terms = {}
            if c.save_terms:
                for n in range(1, N + 1):
                    terms[n] = series.ArrayStore(path=w.path(f"_termg{n}.tmp.npy"),
                                                 shape=(g.nshot, nfull, nf))

            def on_term(n, sl, Tb):
                G = extract(Tb)
                s_n = signs[n - 1]
                if s_n:
                    if n >= 3 and wshot is not None:
                        G_out = G * wshot[:, None, None]
                    else:
                        G_out = G
                    Mg[:, :, sl] += s_n * G_out
                if n in terms:
                    terms[n].write((slice(None), slice(None), sl), G)

            series.run(series.ArrayStore(path=upd.path / "P_f.npy"), A, inner, N, on_term,
                       nfft=nfft, bins=bins, ns=dmeta["ns"], freq_block=c.freq_block,
                       work_dir=w.tmp)
            for n, st in terms.items():
                arr = w.create_array(f"term{n}", (g.nshot, g.nchan, g.ns), np.float32,
                                     {"axes": ["shot", "channel", "time"], "dt": g.dt, "t0": g.t0,
                                      "note": f"series term M_{n} = P (A P)^{n} (unsigned, undamped)"})
                for s0 in range(0, g.nshot, 50):
                    blk = st.read((slice(s0, s0 + 50),))
                    arr[s0:s0 + 50] = spectral.to_time(blk, nfft, g.ns, bins, dmeta["t0"],
                                                       dmeta["dt"])[:, j0:].astype(np.float32)
                arr.flush()
                del arr
                st.path.unlink()
            qc["series_terms"] = N if c.order != 2 else None
            log.kv(logger, "series prediction done" if c.order != 2 else
                   "order-2 prediction done (first product cut to the record length)",
                   terms=N, signs=signs, nfreq=nf)
        elif c.iterations == 0:
            for f0 in range(0, nf, c.freq_block):
                sl = slice(f0, f0 + c.freq_block)
                Lb = None if L_mm is None else np.asarray(L_mm[sl])
                Mb = srme.predict_block(np.asarray(P_mm[sl]), A[sl], inner, Lb)
                Mg[:, :, sl] = extract(Mb)
                if M_mm is not None:
                    M_mm[sl] = Mb
            log.kv(logger, "one-pass prediction done", nfreq=nf, inner=len(inner.nodes),
                   dx=dmeta["dx"])
        else:
            src = np.asarray(upd.array("dm_source"))
            P = np.asarray(P_mm)
            P0, hist = srme.iterate(P, A, inner, c.iterations, mask=(src >= 0),
                                    window=lambda Z: srme.window_time(Z, nfft, bins, dmeta["ns"]),
                                    freq_block=c.freq_block, log=logger.info)
            M = P - P0
            Mg[:] = extract(M)
            p0g = extract(P0)
            if M_mm is not None:
                M_mm[:] = M
            qc["iterations"] = {"n": c.iterations, "relative_update": hist}
            del P, P0, M
        if M_mm is not None:
            M_mm.flush()
        t0, dt = dmeta["t0"], dmeta["dt"]
        v25 = None
        if cfg.use_25d():
            v25 = c.v25d or cfg.dataset.water_velocity
        pred_full = gathers_to_time(Mg, nfft, g.ns, bins, t0, dt, v25)
        del Mg
        if v25 is not None:
            qc["correction_25d"] = {"v": v25, "sigma": "v t / 4"}
            log.kv(logger, "2.5D correction applied", v=v25)
        meta = {"axes": ["shot", "channel", "time"], "dt": g.dt, "t0": g.t0}
        w.save_array("pred_full", pred_full, {**meta, "offsets": (g.dx * offs_j).tolist()})
        pred = np.ascontiguousarray(pred_full[:, j0:])
        w.save_array("pred", pred, {**meta, "offsets": g.offsets.tolist()})
        write_su_product(w, "prediction.su", pred, ing)
        if p0g is not None:
            p0 = gathers_to_time(p0g, nfft, g.ns, bins, t0, dt)[:, j0:]
            w.save_array("p0", p0, {**meta, "offsets": g.offsets.tolist(),
                                    "note": "iterative SRME multiple-free estimate"})
        if (ing.path / "mult.npy").exists():
            tmin = c.diag_tmin
            if tmin is None:
                mc = qc_mute_curve(cfg, g)
                tmin = float(min(p[1] for p in mc)) if mc else g.t0
            qc["fit_to_mult"] = fit_to_reference(pred, np.asarray(ing.array("mult")), g.dt,
                                                 tmin, nfft, bins, freqs)
            f = qc["fit_to_mult"]
            log.kv(logger, "fit to reference mult (diagnostic)",
                   time_corr=round(f["time_corr"] or 0, 3),
                   time_ls_scalar=f"{f['time_ls_scalar']:.4g}" if f["time_ls_scalar"] else None)
        if c.mcg:
            qc["mcg"] = write_mcg(w, c.mcg, P_mm, A, inner, dmeta, g, pred, c.freq_block, logger,
                                  c.aperture, L_mm, v25)
        w.save_json("prediction_qc.json", qc)


def write_mcg(w, traces, P, A, inner, dmeta, g, pred, freq_block, logger, aperture=None,
              L=None, v25=None) -> dict:
    """MCGs for the selected (fldr, channel) output traces: npy [trace, k, time],
    SU (contributions + stacked trace per MCG) and json."""
    nfft, bins = dmeta["nfft"], np.asarray(dmeta["freq_bins"])
    orig_cols = np.asarray(dmeta["orig_shot_index"])
    shot_grid = np.asarray(dmeta["shot_grid"])
    j0 = dmeta["nfull_orig"] - g.nchan
    xk = dmeta["grid_origin"] + dmeta["dx"] * inner.nodes
    gathers, info = [], []
    for t in traces:
        hit = np.flatnonzero(g.shot_fldr == t.fldr)
        if hit.size == 0 or not 1 <= t.channel <= g.nchan:
            raise ValueError(f"predict.mcg: no trace fldr={t.fldr} channel={t.channel}")
        so = int(hit[0])
        col = int(orig_cols[so])
        j = j0 + t.channel - 1                                  # full-offset index
        r = int(shot_grid[col] + dmeta["cable_side"] * dmeta["offset_step"] * j)
        sx = float(g.shot_x[so])
        gx = sx + g.cable_side * float(g.offsets[t.channel - 1])
        wk = None
        if aperture is not None and aperture.half_width is not None:
            wk = apmod.weights(xk - 0.5 * (sx + gx), aperture.half_width, aperture.taper)
            wk = np.where(inner.shot >= 0, wk, 0.0)
        C = mcgmod.contributions(P, A, inner, r, col, freq_block, wk, L=L)  # [f, k]
        gat = spectral.to_time(C.T, nfft, g.ns, bins, dmeta["t0"], dmeta["dt"])
        if v25 is not None:                     # same 2.5D correction as the prediction
            gat = opmod.correction_25d(gat, dmeta["dt"], v25, dmeta["t0"], nfft)
        gat = gat.astype(np.float32)
        stack = gat.sum(axis=0)
        ref = pred[so, t.channel - 1]
        den = float(np.linalg.norm(ref))
        live = np.flatnonzero(np.any(gat != 0, axis=1))
        info.append({"fldr": t.fldr, "channel": t.channel, "sx": sx, "gx": gx,
                     "midpoint": 0.5 * (sx + gx), "offset": float(g.offsets[t.channel - 1]),
                     "xk_live": [float(xk[live[0]]), float(xk[live[-1]])] if live.size else None,
                     "stack_vs_pred_rel": float(np.linalg.norm(stack - ref) / den) if den else None})
        gathers.append(gat)
        log.kv(logger, "MCG", fldr=t.fldr, channel=t.channel, live_positions=int(live.size),
               stack_vs_pred=info[-1]["stack_vs_pred_rel"])
    arr = np.stack(gathers)
    layout = ("per MCG: one trace per live x_k (f2 = x_k, d2 = dx, tracf = k index + 1), "
              "then the stacked trace (mark = 1); fldr = output shot, cdp = MCG number, "
              "sx/gx/offset = output trace (scalco = -10)")
    # mcg.json (the array's sidecar) holds the positions, the traces and the SU layout
    w.save_array("mcg", arr, {"axes": ["trace", "surface_position", "time"], "dt": g.dt,
                              "t0": g.t0, "dx": dmeta["dx"], "nk": len(xk), "xk": xk.tolist(),
                              "traces": info, "su_layout": layout})
    _write_mcg_su(w.path("mcg.su"), arr, xk, info, dmeta["dx"], g)
    return {"n": len(info), "max_stack_vs_pred_rel": max(
        (i["stack_vs_pred_rel"] or 0.0) for i in info)}


def _write_mcg_su(path, arr, xk, info, dx, g) -> None:
    rows, heads = [], []
    for n, (gat, it) in enumerate(zip(arr, info)):
        live = np.flatnonzero(np.any(gat != 0, axis=1))
        ks = list(live) + [None]                                # None = stacked trace
        for k in ks:
            rows.append(gat.sum(axis=0) if k is None else gat[k])
            heads.append((n, k, it))
    h = su.empty_headers(len(rows))
    for i, (n, k, it) in enumerate(heads):
        h["tracl"][i] = i + 1
        h["fldr"][i] = it["fldr"]
        h["cdp"][i] = n + 1
        h["tracf"][i] = 0 if k is None else k + 1
        h["mark"][i] = 1 if k is None else 0
        h["f2"][i] = np.float32(it["midpoint"] if k is None else xk[k])
        h["d2"][i] = np.float32(dx)
        h["offset"][i] = int(round(it["offset"]))
    h["scalco"] = -10
    h["sx"] = np.array([int(round(10 * it["sx"])) for _, _, it in heads], np.int32)
    h["gx"] = np.array([int(round(10 * it["gx"])) for _, _, it in heads], np.int32)
    h["ns"] = g.ns
    h["dt"] = int(round(g.dt * 1e6))
    h["trid"] = 1
    bo = "<" if np.little_endian else ">"
    su.write_su(path, su.encode_headers(h, bo), np.asarray(rows, np.float32), byteorder=bo)
