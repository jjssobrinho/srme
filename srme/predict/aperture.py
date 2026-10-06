"""Prediction with a midpoint-centred aperture (the classic MCG aperture).

For an output trace (receiver x_r, source x_s) only the surface positions x_k near
its midpoint x_m = (x_r + x_s) / 2 contribute:

    m(r, s) = sum_k w(|x_k - x_m|) L[r, k] (A P)[k, s],
    w = 1 for d <= half_width - taper, cosine roll-off to 0 at d = half_width.

The weight depends on r, s and k together, so this is not a matrix product. It is
evaluated directly for the requested output traces only (the acquisition traces),
over the aperture window of each — about n_traces * n_window complex products per
frequency, much less than the full matrix product on a fine grid.

The far flanks of the MCG — where truncation at the cable / line ends and aliasing
leave non-cancelling contributions — are removed; the stationary zone around the
midpoint is kept if the aperture is wide enough (check with MCGs; dipping events
move the stationary point away from the midpoint).
"""

from __future__ import annotations

import numpy as np

from . import srme


def weights(d, half_width: float, taper: float) -> np.ndarray:
    """Aperture weight of distance ``d`` from the midpoint."""
    d = np.abs(np.asarray(d, float))
    x = np.clip((d - (half_width - taper)) / max(taper, 1e-12), 0.0, 1.0)
    return 0.5 + 0.5 * np.cos(np.pi * x)


def _windows(x_mid, x_inner, half_width):
    """Inner indices [n, nwin] covering |x_k - x_mid| < half_width (clipped, -1 = pad)."""
    dk = x_inner[1] - x_inner[0] if len(x_inner) > 1 else 1.0
    nwin = int(np.ceil(2 * half_width / dk)) + 2
    start = np.floor((x_mid - half_width - x_inner[0]) / dk).astype(int)
    k = start[:, None] + np.arange(nwin)[None, :]
    k[(k < 0) | (k >= len(x_inner))] = -1
    return k


def predict_traces(P, A, inner: srme.Inner, rows: np.ndarray, cols: np.ndarray,
                   x_grid_origin: float, grid_dx: float, half_width: float, taper: float,
                   freq_block: int = 16, chunk: int = 2000, L=None) -> np.ndarray:
    """M[i, f] for output traces i = (rows[i], cols[i]) of P [f, ngrid, nshot] with a
    midpoint aperture. ``A`` is A[f], A[f, kx] or an srme.Blend; ``L`` (same shape as P)
    supplies the left factor (second pass), default P."""
    rows = np.asarray(rows)
    cols = np.asarray(cols)
    nf = P.shape[0]
    x_inner = x_grid_origin + grid_dx * inner.nodes
    x_r = x_grid_origin + grid_dx * rows
    x_s = x_grid_origin + grid_dx * _col_nodes(inner, cols)
    x_mid = 0.5 * (x_r + x_s)
    kwin = _windows(x_mid, x_inner, half_width)                      # [n, nwin]
    valid = kwin >= 0
    kk = np.where(valid, kwin, 0)
    wgt = np.where(valid, weights(x_inner[kk] - x_mid[:, None], half_width, taper), 0.0)
    # left factor L[r, k] = P[r, shot(k)]; inner positions without a shot contribute 0
    shot_of_k = np.where(inner.shot[kk] >= 0, inner.shot[kk], 0)
    wgt = np.where(inner.shot[kk] >= 0, wgt, 0.0)
    blend = isinstance(A, srme.Blend)
    wb = A.w[rows, cols] if blend else None
    out = np.zeros((len(rows), nf), np.complex128)
    for f0 in range(0, nf, freq_block):
        sl = slice(f0, f0 + freq_block)
        Pb = np.asarray(P[sl], np.complex128)                         # [nb, ngrid, nshot]
        Lbk = Pb if L is None else np.asarray(L[sl], np.complex128)
        R = inner.right_rows(Pb)                                      # [nb, nk, nshot]
        ARs = [srme.apply_A(R, A.near[sl]), srme.apply_A(R, A.far[sl])] if blend \
            else [srme.apply_A(R, A[sl])]
        for c0 in range(0, len(rows), chunk):
            ci = slice(c0, c0 + chunk)
            r_i, c_i = rows[ci], cols[ci]
            Lw = Lbk[:, r_i[:, None], shot_of_k[ci]]                  # [nb, n, nwin]
            Lw = Lw * wgt[ci][None]
            terms = [np.einsum("fnw,fnw->fn", Lw, AR[:, kk[ci], c_i[:, None]]) for AR in ARs]
            m = terms[0] if not blend else wb[ci][None] * terms[0] + (1 - wb[ci][None]) * terms[1]
            out[ci, sl] = m.T
    return out


def _col_nodes(inner: srme.Inner, cols) -> np.ndarray:
    """Grid node of each data-matrix column (shot)."""
    node_of_shot = np.empty(int(inner.shot.max()) + 1, int)
    has = inner.shot >= 0
    node_of_shot[inner.shot[has]] = inner.nodes[has]
    return node_of_shot[np.asarray(cols)]
