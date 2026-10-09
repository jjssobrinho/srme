"""Eigen-analysis of the SRME series operator (docs/THEORY.md section 7).

For one frequency, the series M = sum (-1)^(n+1) P (A P)^n multiplies by the matrix

    Q[s', s] = (A R)[k(s'), s],     R = P[inner nodes, :],

on the shot index (inner node k(s') holds shot s'): P (AP)^n = L Q^(n-1) (A R). The
series converges iff the spectral radius rho(Q) < 1. These helpers build Q from a data
matrix and an operator, return its eigenpairs, and describe an eigenvector by its energy
along the line and over propagation angles theta = asin(c kx / omega) at the bounce point
(|c kx / omega| >= 1: evanescent).
"""

from __future__ import annotations

import numpy as np

from . import srme


def series_matrix(P_f: np.ndarray, A_f: np.ndarray, inner: srme.Inner) -> np.ndarray:
    """Q [nshot, nshot] for one frequency: P_f [ngrid, nshot], A_f [nkx] (or scalar)."""
    Pb = np.asarray(P_f, np.complex128)[None]
    A_f = np.asarray(A_f)
    Ab = A_f[None] if A_f.ndim == 1 else A_f.reshape(1)       # [1, nkx] or [1] (vertical)
    AR = srme.apply_A(inner.right_rows(Pb), Ab)[0]
    Q = np.zeros((AR.shape[1], AR.shape[1]), complex)
    has = inner.shot >= 0
    Q[inner.shot[has]] = AR[has]
    return Q


def eigenpairs(Q: np.ndarray, threshold: float = 0.0):
    """Eigenvalues with |lambda| > threshold, sorted by decreasing modulus, and their
    eigenvectors (columns, unit norm)."""
    w, V = np.linalg.eig(Q)
    o = np.argsort(-np.abs(w))
    w, V = w[o], V[:, o]
    keep = np.abs(w) > threshold
    return w[keep], V[:, keep] / np.linalg.norm(V[:, keep], axis=0, keepdims=True)


def spectral_radius(Q: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(Q)))) if Q.size else 0.0


def angle_distribution(vec: np.ndarray, dx: float, freq: float, c: float = 1500.0,
                       bins_deg=(0, 15, 30, 45, 60, 70, 80, 90)) -> dict:
    """Energy fractions of an eigenvector (sampled every dx along the line) per
    propagation-angle bin, plus the evanescent fraction (|c kx / omega| >= 1)."""
    v = np.asarray(vec, complex)
    n = len(v)
    E = np.abs(np.fft.fft(v)) ** 2
    kx = 2 * np.pi * np.fft.fftfreq(n, dx)
    s = c * np.abs(kx) / (2 * np.pi * max(freq, 1e-9))
    tot = E.sum()
    prop = s < 1
    th = np.degrees(np.arcsin(np.clip(s, 0, 1)))
    frac = [float(E[prop & (th >= a) & (th < b)].sum() / tot) for a, b in zip(bins_deg[:-1], bins_deg[1:])]
    return {"bins_deg": list(bins_deg), "fraction": frac, "evanescent": float(E[~prop].sum() / tot),
            "mean_abs_sin": float(np.sum(E * np.minimum(s, 1.5)) / tot)}


def position_distribution(vec: np.ndarray, x: np.ndarray, zones: dict) -> dict:
    """Energy fraction of an eigenvector in named position zones {name: (x0, x1)}."""
    E = np.abs(np.asarray(vec)) ** 2
    tot = E.sum()
    x = np.asarray(x, float)
    return {name: float(E[(x >= a) & (x < b)].sum() / tot) for name, (a, b) in zones.items()}
