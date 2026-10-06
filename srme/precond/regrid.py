"""Interpolation of the data to a twice finer surface grid (25 m -> 12.5 m).

Why: the surface sum of SRME is spatially aliased above c / (2 dx) = 30 Hz on a
25 m grid (near-horizontal energy folds into the propagating band); on 12.5 m it
is alias-free up to 60 Hz, which covers the useful band.

Fine grid: positions x = x0 + n dx/2. Fine shot index i (original shots at even
i), offset index o (h = o dx/2), receiver behind the source. Fine CMP index
mu = 2 i + cable_side * o. A fine CMP needs offsets every dx (25 m), o = mu (mod 2):

* mu even (existing CMPs): measured offsets every 2 dx (50 m); the other half
  (fine shot i odd) is interpolated along offset;
* mu odd (new CMPs, half-way): no traces; each is the average of the two
  neighbouring even CMPs' predictions at the odd offsets it needs.

Offset interpolation in a CMP gather (hybrid, blended over ``split`` metres):

* near offsets: NMO with the water velocity + parabolic Radon in sliding offset
  windows (q range scaled with offset^2). Accurate where NMO is valid
  (~0.4-2 % on synthetic hyperbolas below 1 km).
* far offsets: no NMO (it cannot represent events arriving before h / 1500, e.g.
  head waves overtaking the direct arrival beyond ~2 km here), local linear Radon
  (slant stack) in time x offset windows, so that every event is locally straight.
  |p| <= p_max covers all physical CMP slopes (< 1/1500 s/m).

Both use sparse IRLS model weights shared over frequency (Sacchi & Ulrych 1995):
the unaliased low frequencies select the slopes used at the aliased high ones.
Windows are cos^2 bumps with centres every half width (exact partition of unity).
Measured (and near-offset reconstructed) traces are never modified.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import nearoffset as no
from . import nmo, radon

# fine-grid trace flags (superset of srme.precond.nearoffset codes 0..3)
MISSING, MEASURED, INTERP_OFFSET, INTERP_MIDPOINT = 0, 1, 4, 5
FLAG_NAMES = {0: "missing", 1: "measured", 2: "reconstructed_cmp", 3: "reconstructed_shot",
              4: "interpolated_offset", 5: "interpolated_midpoint"}


@dataclass
class Params:
    velocity: list = field(default_factory=lambda: [[0.0, 1500.0]])
    fmax: float = 70.0
    damping: float = 1e-3
    iters: int = 3
    upsample: int = 4
    min_traces: int = 4           # per window, else the window is skipped
    # near offsets: NMO + parabolic Radon
    par_window: float = 700.0     # m
    q_min: float = -0.40          # s, residual moveout at 1000 m
    q_max: float = 0.05
    # far offsets: time x offset windowed linear Radon, no NMO
    lin_window: float = 500.0     # m
    lin_twindow: float = 0.3      # s
    p_max: float = 7.0e-4         # s/m
    split: list = field(default_factory=lambda: [800.0, 1200.0])   # m, parabolic -> linear
    holdout_every: int = 25       # QC: every n-th even CMP


def centres(hmax: float, width: float) -> np.ndarray:
    return np.arange(0.0, hmax + width / 2 + 1e-9, width / 2)


def bump(x, centre: float, width: float) -> np.ndarray:
    """cos^2 bump of half-width width/2: bumps at centres k*width/2 sum to 1."""
    u = (np.asarray(x, float) - centre) / width
    return np.where(np.abs(u) < 0.5, np.cos(np.pi * u) ** 2, 0.0)


def _offset_windows(data, h_have, h_out, dt, p: Params, kind: str, cache):
    """Sum over offset windows of bump-weighted Radon predictions (no normalisation)."""
    nt = data.shape[-1]
    pred = np.zeros((len(h_out), nt))
    wsum = np.zeros(len(h_out))
    width = p.par_window if kind == "parabolic" else p.lin_window
    pax = radon.p_axis(p.p_max, p.fmax, width) if kind == "linear" else None
    for c in centres(max(h_have.max(), h_out.max()), width):
        sel = np.abs(h_have - c) < width / 2
        w_out = bump(h_out, c, width)
        tgt = w_out > 0
        if sel.sum() < p.min_traces or not tgt.any():
            continue
        if kind == "linear":
            pc, _ = radon.interpolate_linear(data[sel], h_have[sel], h_out[tgt], dt, pax, c,
                                             p.fmax, p.damping, p.iters, cache)
        else:
            h_ref = max(c + width / 2, 1000.0)
            s = (h_ref / 1000.0) ** 2
            q = radon.q_axis(p.q_min * s, p.q_max * s, p.fmax)
            pc, _ = radon.interpolate(data[sel], h_have[sel], h_out[tgt], dt, q, h_ref,
                                      p.fmax, p.damping, p.iters, cache)
        pred[tgt] += w_out[tgt, None] * pc
        wsum[tgt] += w_out[tgt]
    return pred, wsum


def interp_parabolic(traces, h_have, h_out, dt, p: Params, cache=None):
    """NMO + windowed parabolic Radon. Returns (pred, wsum)."""
    corr = nmo.nmo(traces, h_have, dt, p.velocity, upsample=p.upsample)
    pred, wsum = _offset_windows(corr, h_have, h_out, dt, p, "parabolic", cache)
    ok = wsum > 0
    pred[ok] /= wsum[ok, None]
    out = np.zeros_like(pred)
    if ok.any():
        out[ok] = nmo.inverse_nmo(pred[ok], h_out[ok], dt, p.velocity, upsample=p.upsample)
    return out, wsum


def interp_linear_tx(traces, h_have, h_out, dt, p: Params, cache=None):
    """Time x offset windowed linear Radon, no NMO. Returns (pred, wsum)."""
    nt = traces.shape[-1]
    nts = max(4, int(round(p.lin_twindow / dt)))
    out = np.zeros((len(h_out), nt))
    wsum = np.zeros(len(h_out))
    for c in np.arange(0, nt + nts // 2 + 1, nts // 2):
        wt = bump(np.arange(nt), c, nts)
        nz = np.flatnonzero(wt > 0)
        if nz.size == 0:
            continue
        a, b = nz[0], nz[-1] + 1
        seg = traces[:, a:b] * wt[None, a:b]
        if not np.any(seg):
            continue
        pr, ws = _offset_windows(seg, h_have, h_out, dt, p, "linear", cache)
        ok = ws > 0
        pr[ok] /= ws[ok, None]
        out[:, a:b] += pr
        wsum = np.maximum(wsum, ws)
    return out, wsum


def interp_gather(traces: np.ndarray, h_have: np.ndarray, h_out: np.ndarray, dt: float,
                  p: Params, cache: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Hybrid CMP offset interpolation. Returns (pred [nout, nt], predicted mask [nout])."""
    h_have = np.asarray(h_have, float)
    h_out = np.asarray(h_out, float)
    nt = traces.shape[-1]
    pred = np.zeros((len(h_out), nt))
    ok = np.zeros(len(h_out), bool)
    if len(h_have) < p.min_traces or len(h_out) == 0:
        return pred, ok
    h1, h2 = p.split
    u = np.clip((np.abs(h_out) - h1) / max(h2 - h1, 1e-9), 0, 1)
    w_near = 0.5 + 0.5 * np.cos(np.pi * u)
    near = w_near > 0
    far = w_near < 1
    if near.any():
        use = np.abs(h_have) <= h2 + p.par_window
        if use.sum() >= p.min_traces:
            pn, wn = interp_parabolic(traces[use], h_have[use], h_out[near], dt, p, cache)
            pred[near] += w_near[near, None] * pn
            okn = np.zeros(len(h_out), bool)
            okn[np.flatnonzero(near)] = wn > 0
            ok |= okn
    if far.any():
        pf, wf = interp_linear_tx(traces, h_have, h_out[far], dt, p, cache)
        pred[far] += (1 - w_near[far])[:, None] * pf
        okf = np.zeros(len(h_out), bool)
        okf[np.flatnonzero(far)] = wf > 0
        ok |= okf
    return pred, ok


def _band_errors(pred, ref, dt, bands=((5, 30), (30, 45), (45, 60))):
    f = np.fft.rfftfreq(ref.shape[-1], dt)
    P, R = np.fft.rfft(pred, axis=-1), np.fft.rfft(ref, axis=-1)
    out = []
    for lo, hi in bands:
        b = (f >= lo) & (f < hi)
        den = np.linalg.norm(R[..., b])
        out.append(float(np.linalg.norm(P[..., b] - R[..., b]) / den) if den > 0 else np.nan)
    return out


def _job(args):
    tr, h_have, h_out, dt, p = args
    return interp_gather(tr, h_have, h_out, dt, p, _WORKER_CACHE)


_WORKER_CACHE: dict = {}


def regrid(full: np.ndarray, flags: np.ndarray, dx: float, dt: float, p: Params,
           cable_side: int = -1, log=None, workers: int = 1) -> tuple[np.ndarray, np.ndarray, dict]:
    """Interpolate ``full`` [nshot, nfull, nt] (contiguous shots every dx, offsets
    j * dx) to fine [2 nshot - 1, 2 nfull - 1, nt] (shots and offsets every dx/2).
    Returns (fine cube float32, fine flags int8, stats)."""
    nshot, nfull, nt = full.shape
    nsf, nof = 2 * nshot - 1, 2 * nfull - 1
    hf = 0.5 * dx * np.arange(nof)
    fine = np.zeros((nsf, nof, nt), np.float32)
    fflags = np.zeros((nsf, nof), np.int8)
    fine[0::2, 0::2] = full
    fflags[0::2, 0::2] = flags
    acc_w = np.zeros((nsf, nof), np.float32)          # weights of midpoint averages
    have_orig = flags != no.MISSING
    c = cable_side
    mus = sorted({2 * i + c * o for i in range(0, nsf, 2) for o in range(0, nof, 2)})
    stats = {"even_cmps": len(mus), "holdout_offset": [], "holdout_midpoint": []}
    cache: dict = {}

    def cmp_cells(mu, parity):
        """(i, o) cells of CMP mu with offsets of the given parity inside the grid."""
        out = []
        for o in range(parity, nof, 2):
            num = mu - c * o
            if num % 2 == 0 and 0 <= num // 2 < nsf:
                out.append((num // 2, o))
        return out

    def available(mu):
        cells = [(i, o) for i, o in cmp_cells(mu, 0) if i % 2 == 0 and have_orig[i // 2, o // 2]]
        tr = np.stack([full[i // 2, o // 2] for i, o in cells]) if cells else np.zeros((0, nt))
        return cells, tr

    def job(mu):
        cells, tr = available(mu)
        h_have = np.array([hf[o] for _, o in cells])
        even_t = [(i, o) for i, o in cmp_cells(mu, 0)
                  if not (i % 2 == 0 and have_orig[i // 2, o // 2])]
        odd_o = sorted({o for o in range(1, nof, 2)
                        if any((mu + d - c * o) % 2 == 0 and 0 <= (mu + d - c * o) // 2 < nsf
                               for d in (-1, 1))})
        h_out = np.array([hf[o] for _, o in even_t] + [hf[o] for o in odd_o])
        return (cells, tr, h_have, even_t, odd_o), (tr, h_have, h_out, dt, p)

    def results():
        if workers <= 1:
            for mu in mus:
                meta, args = job(mu)
                yield mu, meta, interp_gather(*args[:4], p, cache)
        else:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for start in range(0, len(mus), 4 * workers):
                    chunk = mus[start:start + 4 * workers]
                    jobs = [job(mu) for mu in chunk]
                    for mu, (meta, _), res in zip(chunk, jobs,
                                                  ex.map(_job, [j[1] for j in jobs])):
                        yield mu, meta, res

    for n, (mu, (cells, tr, h_have, even_t, odd_o), (pred, ok)) in enumerate(results()):
        ne = len(even_t)
        for k, (i, o) in enumerate(even_t):
            if ok[k]:
                fine[i, o] = pred[k]
                fflags[i, o] = INTERP_OFFSET
        for k, o in enumerate(odd_o):
            if not ok[ne + k]:
                continue
            for d in (-1, 1):
                num = mu + d - c * o
                if num % 2 == 0 and 0 <= num // 2 < nsf:
                    i = num // 2
                    fine[i, o] += 0.5 * pred[ne + k]
                    acc_w[i, o] += 0.5
        # QC on a subset of CMPs (harder than the real job: 2x the gaps)
        if p.holdout_every and n % p.holdout_every == 0 and len(cells) >= 2 * p.min_traces:
            order = np.argsort(h_have)
            keep, drop = order[0::2], order[1::2]
            pk, okk = interp_gather(tr[keep], h_have[keep], h_have[drop], dt, p, cache)
            if okk.all():
                stats["holdout_offset"].append(_band_errors(pk, tr[drop], dt))
            # midpoint: this CMP from its neighbours 12.5 m away (mu -+ 2)
            nb = [available(mu + d) for d in (-2, 2)]
            if all(len(cl) >= p.min_traces for cl, _ in nb):
                pa, oka = interp_gather(nb[0][1], np.array([hf[o] for _, o in nb[0][0]]),
                                        h_have, dt, p, cache)
                pb, okb = interp_gather(nb[1][1], np.array([hf[o] for _, o in nb[1][0]]),
                                        h_have, dt, p, cache)
                good = oka & okb
                if good.any():
                    stats["holdout_midpoint"].append(
                        _band_errors(0.5 * (pa[good] + pb[good]), tr[good], dt))
        if log and n % 100 == 0:
            log(f"regrid CMP {n + 1}/{len(mus)}")
    mid = acc_w > 0
    fine[mid] /= acc_w[mid, None]
    fflags[mid] = INTERP_MIDPOINT
    for key in ("holdout_offset", "holdout_midpoint"):
        a = np.asarray(stats[key], float).reshape(-1, 3)
        stats[key] = {"n": int(len(a)), "bands_hz": [[5, 30], [30, 45], [45, 60]],
                      "median": np.nanmedian(a, axis=0).tolist() if len(a) else None,
                      "p90": np.nanpercentile(a, 90, axis=0).tolist() if len(a) else None}
    stats["note"] = ("holdout_offset: every other measured trace of a CMP (100 m gaps) "
                     "re-predicted; holdout_midpoint: CMP predicted from neighbours 12.5 m "
                     "away. Both are harder than the real job (50 m gaps, 6.25 m).")
    stats["flags"] = {FLAG_NAMES[k]: int((fflags == k).sum()) for k in FLAG_NAMES}
    return fine, fflags, stats
