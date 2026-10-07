"""Reciprocity and data-matrix assembly on the regular surface grid.

Data matrix ``P[r, s]``: row r = surface grid node (receiver position,
x = grid_origin + r dx), column s = shot index (shot positions, also on the
grid). Per frequency it is stored as ``P_f[f, r, s]``.

Filling rules for shot s at grid node g_s, full offset index j (h = j dx):
* measured side: r = g_s + cable_side * j  <- trace (s, j)            [direct]
* other side:    r = g_s - cable_side * j  <- trace (s', j) of the shot s' at
  node r, whose receiver at distance j sits at g_s                     [reciprocity]
  valid because sources and receivers are at the same depth and of the same
  type (pressure), so P(x_r, x_s) = P(x_s, x_r).
If no shot exists at node r (line ends, missing shots) the entry is a gap.

Entry flags (``dm_flags[r, s]``):
"""

from __future__ import annotations

import numpy as np

from . import nearoffset as no

OUTSIDE, MEASURED, RECONSTRUCTED, RECIP_MEASURED, RECIP_RECONSTRUCTED, GAP = range(6)
FLAG_NAMES = {OUTSIDE: "outside_aperture", MEASURED: "measured",
              RECONSTRUCTED: "reconstructed", RECIP_MEASURED: "reciprocal_of_measured",
              RECIP_RECONSTRUCTED: "reciprocal_of_reconstructed", GAP: "gap"}
__doc__ += "\n".join(f"  {k} {v}" for k, v in FLAG_NAMES.items())


def _kind(trace_flag: int, reciprocal: bool) -> int:
    if trace_flag == no.MISSING:
        return GAP
    if trace_flag == no.MEASURED:
        return RECIP_MEASURED if reciprocal else MEASURED
    return RECIP_RECONSTRUCTED if reciprocal else RECONSTRUCTED


def build_index(shot_grid: np.ndarray, ngrid: int, trace_flags: np.ndarray,
                cable_side: int = -1, reciprocity: bool = True,
                data_shot: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (src [ngrid, ncol] flat index ``ishot * nfull + j`` or -1,
    flags [ngrid, ncol] int8). Column s sits at node shot_grid[s] and takes its traces
    from gather ``data_shot[s]`` (default s; virtual shots of a line extension point
    to the edge gather they replicate)."""
    nfull = trace_flags.shape[1]
    nshot = len(shot_grid)
    ds = np.arange(nshot) if data_shot is None else np.asarray(data_shot)
    src = -np.ones((ngrid, nshot), dtype=np.int64)
    flags = np.full((ngrid, nshot), OUTSIDE, dtype=np.int8)
    shot_of_grid = -np.ones(ngrid, dtype=np.int64)
    shot_of_grid[shot_grid] = np.arange(nshot)
    lut = np.array([[_kind(f, rc) for rc in (False, True)] for f in range(8)], dtype=np.int8)
    j = np.arange(nfull)
    for s, g in enumerate(shot_grid):
        # measured side
        r = g + cable_side * j
        ok = (r >= 0) & (r < ngrid)
        src[r[ok], s] = ds[s] * nfull + j[ok]
        flags[r[ok], s] = lut[trace_flags[ds[s], j[ok]], 0]
        if not reciprocity:
            continue
        # reciprocal side (j = 0 is the same trace, already set)
        r = g - cable_side * j[1:]
        jj = j[1:]
        ok = (r >= 0) & (r < ngrid)
        r, jj = r[ok], jj[ok]
        s2 = shot_of_grid[r]
        has = s2 >= 0
        flags[r[~has], s] = GAP
        r, jj, s2 = r[has], jj[has], s2[has]
        src[r, s] = ds[s2] * nfull + jj
        flags[r, s] = lut[trace_flags[ds[s2], jj], 1]
    src[flags == GAP] = -1
    return src, flags


def coverage(flags: np.ndarray, shot_grid: np.ndarray) -> dict:
    """Counts per flag, overall and for the square shot-node block P[K, S]."""
    sq = flags[shot_grid]
    return {"all": {FLAG_NAMES[k]: int((flags == k).sum()) for k in FLAG_NAMES},
            "shot_nodes": {FLAG_NAMES[k]: int((sq == k).sum()) for k in FLAG_NAMES}}


def assemble(out: np.ndarray, spectra: np.ndarray, src: np.ndarray, freq_block: int = 32) -> None:
    """Fill ``out[f, r, s]`` from ``spectra[ishot, j, f]`` using ``src`` (frequency blocks)."""
    nshot, nfull, nf = spectra.shape
    flat = spectra.reshape(nshot * nfull, nf)
    rr, cc = np.nonzero(src >= 0)
    idx = src[rr, cc]
    for f0 in range(0, nf, freq_block):
        f1 = min(nf, f0 + freq_block)
        blk = np.zeros((f1 - f0,) + src.shape, dtype=out.dtype)
        blk[:, rr, cc] = flat[idx, f0:f1].T
        out[f0:f1] = blk


def extract_gathers(P: np.ndarray, shot_grid: np.ndarray, offsets_j: np.ndarray,
                    cable_side: int = -1, columns: np.ndarray | None = None) -> np.ndarray:
    """Inverse indexing for the measured side: ``P[..., r, s]`` -> ``[..., s, j]`` at
    r = g_s + cable_side * j (rows outside the grid give zeros). ``columns`` selects
    which columns (shots) to extract; ``shot_grid`` then holds their grid nodes."""
    ngrid = P.shape[-2]
    r = shot_grid[:, None] + cable_side * np.asarray(offsets_j)[None, :]
    ok = (r >= 0) & (r < ngrid)
    out = np.zeros(P.shape[:-2] + r.shape, dtype=P.dtype)
    cols = np.arange(len(shot_grid)) if columns is None else np.asarray(columns)
    s = np.broadcast_to(cols[:, None], r.shape)
    out[..., ok] = P[..., r[ok], s[ok]]
    return out


def offset_taper_weights(ngrid: int, shot_grid: np.ndarray, dx: float, hmax: float,
                         taper: float) -> np.ndarray:
    """w[r, s] = 1 for |x_r - x_s| <= hmax - taper, cosine to 0 just beyond hmax."""
    h = dx * np.abs(np.arange(ngrid)[:, None] - np.asarray(shot_grid)[None, :])
    u = np.clip((h - (hmax - taper)) / max(taper + dx, 1e-12), 0.0, 1.0)
    return (0.5 + 0.5 * np.cos(np.pi * u)).astype(np.float32)


def extend_line(shot_grid: np.ndarray, ngrid: int, dx: float, left: float, right: float
                ) -> dict:
    """Virtual shots replicating the edge gathers, ``left`` m before the first shot node
    and ``right`` m after the last, at the shot step. Returns the new column layout
    (sorted by node): ``shot_grid``, ``data_shot`` (gather index each column takes its
    traces from), ``virtual`` (bool per column), ``n_left``, ``n_right``, ``shift``
    (nodes added at the start of the grid; old node r is new node r + shift),
    ``ngrid`` and ``step`` (nodes)."""
    sg = np.asarray(shot_grid)
    steps = np.diff(sg)
    step = int(np.min(steps[steps > 0])) if len(sg) > 1 else 1
    nl = int(round(left / (step * dx)))
    nr = int(round(right / (step * dx)))
    vl = sg[0] - step * np.arange(nl, 0, -1)
    vr = sg[-1] + step * np.arange(1, nr + 1)
    shift = int(max(0, -vl.min())) if nl else 0
    new_grid = np.concatenate([vl, sg, vr]) + shift
    n_new = int(max(ngrid + shift, new_grid.max() + 1))
    data_shot = np.concatenate([np.zeros(nl, int), np.arange(len(sg)),
                                np.full(nr, len(sg) - 1)])
    virtual = np.concatenate([np.ones(nl, bool), np.zeros(len(sg), bool), np.ones(nr, bool)])
    return {"shot_grid": new_grid, "data_shot": data_shot, "virtual": virtual,
            "n_left": nl, "n_right": nr, "shift": shift, "ngrid": n_new, "step": step}


def extension_weights(shot_grid: np.ndarray, virtual: np.ndarray, dx: float,
                      taper: float) -> np.ndarray:
    """Per-column weight: 1 on real shots, cosine from 0 at the outermost virtual shot
    to 1 at ``taper`` m inwards on the virtual ones."""
    sg = np.asarray(shot_grid, float)
    w = np.ones(len(sg))
    if taper <= 0 or not virtual.any():
        return w
    lo, hi = sg.min(), sg.max()
    d = dx * np.minimum(sg - lo, hi - sg)
    u = np.clip(d / taper, 0.0, 1.0)
    return np.where(virtual, 0.5 - 0.5 * np.cos(np.pi * u), 1.0)


def entry_weights(col_w: np.ndarray, shot_grid: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """w[r, s] = weight of the column whose trace fills entry (r, s): s itself for the
    measured side, the shot at node r for reciprocal entries."""
    ngrid, ncol = flags.shape
    col_of_node = -np.ones(ngrid, int)
    col_of_node[np.asarray(shot_grid)] = np.arange(ncol)
    recip = np.isin(flags, [RECIP_MEASURED, RECIP_RECONSTRUCTED])
    prov = np.where(recip, col_of_node[:, None], np.arange(ncol)[None, :])
    return np.asarray(col_w)[np.maximum(prov, 0)].astype(np.float32)
