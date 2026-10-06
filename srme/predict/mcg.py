"""Multiple Contribution Gathers (MCG) for selected output traces.

For an output trace (receiver node r, shot column s) the predicted multiple is the
sum over the surface positions x_k (the inner grid) of the contributions

    C_k(f) = L[r, k](f) * (A P)[k, s](f),       m(r, s, f) = sum_k C_k(f),

i.e. p(x_r, x_k) * a * p(x_k, x_s) in time. The gather of C_k over x_k is the 2D
equivalent of a 3D MCG: events are flat around the stationary (specular bounce)
points, and their sum is the predicted trace. It shows the effective aperture,
truncation at the cable ends / line ends and aliasing (oscillating, non-stationary
contributions) directly.

With the kx operator, A acts along x_k on the right-hand factor (a spatial
convolution), so each C_k already includes that operator; summing the C_k
reproduces the prediction exactly.
"""

from __future__ import annotations

import numpy as np

from . import srme


def contributions(P, A, inner: srme.Inner, r: int, s: int, freq_block: int = 32,
                  weights: np.ndarray | None = None, L=None) -> np.ndarray:
    """C[f, k] (complex128) for output row ``r`` and column ``s`` of P [f, ngrid, nshot].
    ``A`` is A[f], A[f, kx] or an srme.Blend; ``weights`` [nk] (aperture) multiply C;
    ``L`` (same shape as P) supplies the left factor (second pass), default P."""
    nf = P.shape[0]
    nk = len(inner.nodes)
    out = np.zeros((nf, nk), np.complex128)
    has = inner.shot >= 0
    left = P if L is None else L                                        # second pass: P0
    for f0 in range(0, nf, freq_block):
        sl = slice(f0, f0 + freq_block)
        row = np.asarray(left[sl, r, :], np.complex128)                 # [nb, nshot]
        Lk = np.zeros((row.shape[0], nk), np.complex128)
        Lk[:, has] = row[:, inner.shot[has]]
        col = np.asarray(P[sl, :, s], np.complex128)[:, :, None]        # [nb, ngrid, 1]
        R = inner.right_rows(col)                                       # [nb, nk, 1]
        if isinstance(A, srme.Blend):
            w = A.w[r, s]
            AR = w * srme.apply_A(R, A.near[sl])[:, :, 0] + \
                (1 - w) * srme.apply_A(R, A.far[sl])[:, :, 0]
        else:
            AR = srme.apply_A(R, A[sl])[:, :, 0]
        out[sl] = Lk * AR
    if weights is not None:
        out *= np.asarray(weights)[None, :]
    return out
