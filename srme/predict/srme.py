"""Multiple prediction in the data-matrix domain, frequency by frequency.

Matrices are stored as ``P[f, r, s]`` (grid node r, shot s). The surface
integral runs over an *inner* grid: regular nodes from the first to the last
shot at the shot spacing. The left factor needs a shot at each inner node
(column P[:, k]); inner nodes without a shot (missing shots) contribute zero.
The right factor is a row block P[node_k, :], available at every node.

    M[r, s] = sum_k  L[r, k] * (A P)[k, s]
    one pass:     L = P            (M = P A P)
    iterative:    L = P0_i, P0_{i+1} = P - M_i, with P0_0 = P
                  (fixed point P0 = P - P0 A P, i.e. P - P0 = P0 A P exactly)

``A`` is a vector A[f] (vertical incidence, scalar per frequency) or a matrix
A[f, kx] applied along the inner axis by FFT with zero padding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import spectral


@dataclass
class Inner:
    nodes: np.ndarray        # [nk] grid node of each inner position (regular)
    shot: np.ndarray         # [nk] shot index at that node or -1
    dx: float                # spacing of the inner grid (m)
    weight: np.ndarray | None = None   # [nk] taper of the surface integral (None = 1)

    def with_edge_taper(self, width: float) -> "Inner":
        """Cosine taper of the surface integral over ``width`` metres at both ends of
        the inner grid (0 at the outermost node, 1 from ``width`` inwards). It turns
        the abrupt truncation of the sum at the line ends into a smooth one, which
        suppresses the diffraction-like truncation arcs in the prediction."""
        n = len(self.nodes)
        w = np.ones(n)
        if width > 0 and n > 1:
            d = self.dx * np.minimum(np.arange(n), np.arange(n)[::-1])   # distance to end
            x = np.clip(d / width, 0, 1)
            w = 0.5 - 0.5 * np.cos(np.pi * x)
        return Inner(self.nodes, self.shot, self.dx, w)

    def right_rows(self, Pb: np.ndarray) -> np.ndarray:
        """Right factor rows P[node_k, :] times the integral weight (complex128)."""
        R = np.asarray(Pb[:, self.nodes, :], np.complex128)
        return R if self.weight is None else R * self.weight[None, :, None]

    @classmethod
    def from_shots(cls, shot_grid: np.ndarray, grid_dx: float) -> "Inner":
        sg = np.asarray(shot_grid)
        if len(sg) == 1:
            return cls(sg.copy(), np.zeros(1, int), grid_dx)
        steps = np.diff(np.sort(sg))
        step = int(np.min(steps[steps > 0]))
        if np.any(steps % step):
            raise ValueError("shot nodes are not on a regular sub-grid")
        nodes = np.arange(sg.min(), sg.max() + 1, step)
        shot = -np.ones(len(nodes), dtype=int)
        shot[(sg - sg.min()) // step] = np.arange(len(sg))
        return cls(nodes, shot, step * grid_dx)

    @property
    def missing(self) -> int:
        return int(np.sum(self.shot < 0))


@dataclass
class Blend:
    """Two operators combined by output offset: M = w * L(A_near P) + (1 - w) * L(A_far P),
    with w [ngrid, nshot] a weight on the predicted data-matrix entries (1 at near
    offsets |x_r - x_s|, 0 at far offsets). Used for the offset-dependent anti-alias
    mask: aliasing of near-horizontal energy corrupts near-offset predictions, while
    far-offset multiples need the steep inner angles the mask removes."""
    near: np.ndarray
    far: np.ndarray
    w: np.ndarray

    def __getitem__(self, sl) -> "Blend":
        return Blend(self.near[sl], self.far[sl], self.w)


def offset_weights(ngrid: int, shot_grid: np.ndarray, dx: float, h1: float, h2: float
                   ) -> np.ndarray:
    """w[r, s] = 1 for |x_r - x_s| <= h1, cosine to 0 at h2."""
    h = dx * np.abs(np.arange(ngrid)[:, None] - np.asarray(shot_grid)[None, :])
    x = np.clip((h - h1) / max(h2 - h1, 1e-12), 0, 1)
    return 0.5 + 0.5 * np.cos(np.pi * x)


def apply_A(X: np.ndarray, A: np.ndarray) -> np.ndarray:
    """X [nb, nk, ncol]; A [nb] (vertical) or [nb, nkx] (applied along nk)."""
    if A.ndim == 1:
        return X * A[:, None, None]
    nk = X.shape[1]
    Xk = np.fft.fft(X, n=A.shape[1], axis=1)
    return np.fft.ifft(Xk * A[:, :, None], axis=1)[:, :nk]


def left_factor(Pb: np.ndarray, inner: Inner) -> np.ndarray:
    L = np.zeros(Pb.shape[:2] + (len(inner.nodes),), dtype=np.complex128)
    has = inner.shot >= 0
    L[:, :, has] = Pb[:, :, inner.shot[has]]
    return L


def predict_block(Pb: np.ndarray, Ab: np.ndarray, inner: Inner,
                  Lb: np.ndarray | None = None) -> np.ndarray:
    """M = L (A P) for a block of frequencies; ``Lb`` defaults to P (one pass)."""
    Pb = np.asarray(Pb, dtype=np.complex128)
    L = left_factor(Pb, inner) if Lb is None else left_factor(np.asarray(Lb, np.complex128), inner)
    R = inner.right_rows(Pb)
    if isinstance(Ab, Blend):
        w = Ab.w[None]
        return w * (L @ apply_A(R, Ab.near)) + (1 - w) * (L @ apply_A(R, Ab.far))
    return L @ apply_A(R, Ab)


def window_time(Z: np.ndarray, nfft: int, bins: np.ndarray, ns: int, chunk: int = 20000) -> None:
    """In place: band-limited spectra Z[f, ...] -> time, keep the first ``ns``
    samples (the record length), -> spectra. Prevents iterates from growing into
    the zero padding and wrapping around."""
    nf = Z.shape[0]
    Z2 = Z.reshape(nf, -1)
    for c0 in range(0, Z2.shape[1], chunk):
        X = Z2[:, c0:c0 + chunk].T
        x = spectral.to_time(X, nfft, ns, bins)
        Z2[:, c0:c0 + chunk] = spectral.to_freq(x, nfft, bins).T


def iterate(P: np.ndarray, A: np.ndarray, inner: Inner, niter: int,
            mask: np.ndarray | None = None, window=None, freq_block: int = 16,
            log=None) -> tuple[np.ndarray, list[float]]:
    """Iterative SRME. ``P`` [nf, ngrid, nshot] in memory. Returns (P0, rel. updates)."""
    P = np.asarray(P)
    # Work in the input precision (complex64 on real data: ~4 copies of P in RAM).
    dtype = np.result_type(P.dtype, np.complex64)
    ops = [A.near, A.far] if isinstance(A, Blend) else [A]
    APs = []
    for Ai in ops:
        AP = np.empty((P.shape[0], len(inner.nodes), P.shape[2]), dtype=dtype)
        for f0 in range(0, P.shape[0], freq_block):
            sl = slice(f0, f0 + freq_block)
            AP[sl] = apply_A(inner.right_rows(P[sl]), Ai[sl])
        APs.append(AP)
    P0 = P.astype(dtype)
    history = []
    for it in range(niter):
        new = np.empty_like(P0)
        for f0 in range(0, P.shape[0], freq_block):
            sl = slice(f0, f0 + freq_block)
            L = left_factor(P0[sl], inner)
            if isinstance(A, Blend):
                w = A.w[None]
                M = w * (L @ APs[0][sl].astype(np.complex128)) \
                    + (1 - w) * (L @ APs[1][sl].astype(np.complex128))
            else:
                M = L @ APs[0][sl].astype(np.complex128)
            new[sl] = P[sl] - M
        if mask is not None:
            new *= mask[None]
        if window is not None:
            window(new)
        change = float(np.linalg.norm(new - P0) / max(np.linalg.norm(P0), 1e-300))
        history.append(change)
        if log:
            log(f"iteration {it + 1}/{niter}: relative update {change:.3e}")
        P0 = new
    return P0, history
