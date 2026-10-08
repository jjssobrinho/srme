"""Tight frames used by the transform-domain steps (NumPy only).

LogGaborFrame (1D, along time) — analytic, Gaussian in log-frequency
--------------------------------------------------------------------
Equations in docs/THEORY.md section 11.1: band scales f_s = fmax 2^(-s/V) down to
fmin, windows G_s Gaussian in log2(f) (width ``sigma`` octaves), a low-pass and a
high-pass residual made of the same Gaussians continued on the log lattice outside
the band (G_L^2 = sum of the virtual scales below, G_H^2 above: smooth plateaus),
all divided by sqrt(sum G^2) so that sum_k Psi_k^2 = 1. Analysis W_k = ifft(sqrt(h) Psi_k X) on f >= 0 (h = 2 inside,
1 at DC / Nyquist) is an isometry; synthesis Re ifft(sum_k sqrt(h) Psi_k fft(W_k))
is its adjoint and its inverse. Traces are zero-padded at the end by 2P samples,
P = pad_sigmas x the time width of the lowest scale (section 11.4).

WedgeFrame (2D, trace x time) — curvelet-like, redundant
--------------------------------------------------------
On the (kx, f) plane normalised to [-1, 1], radial windows R_j(|k|) (log2-spaced
centres, cos^2 / sin^2 partition) times angular windows A_{j,l}(theta mod pi)
(equally spaced orientations, cos^2 partition, ``nangles`` at the first
directional scale, doubling every second scale — parabolic-like scaling). The
coarsest scale is isotropic. W_{j,l} = sqrt(R_j A_{j,l}), sum W^2 = 1, and W(k)
= W(-k), so the coefficients of a real gather are real:

    analysis:  c_{j,l} = irfft2(W_{j,l} rfft2(x))
    synthesis: x = irfft2(sum_{j,l} W_{j,l} rfft2(c_{j,l}))

The frame is tight (synthesis = adjoint of analysis, synthesis(analysis(x)) = x,
||analysis(x)||^2 = ||x||^2), not the decimated FDCT: memory is
nwedges x padded gather.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import next_fast_len


def _partition(u: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Squared responses [n, ...] of a cos^2/sin^2 partition along u (sum = 1)."""
    n = len(centres)
    out = np.zeros((n,) + u.shape)
    if n == 1:
        out[0] = 1.0
        return out
    out[0][u <= centres[0]] = 1.0
    for j in range(n - 1):
        a, b = centres[j], centres[j + 1]
        sel = (u > a) & (u <= b)
        s = (u[sel] - a) / (b - a)
        out[j][sel] = np.cos(0.5 * np.pi * s) ** 2
        out[j + 1][sel] = np.sin(0.5 * np.pi * s) ** 2
    out[-1][u > centres[-1]] = 1.0
    return out


class LogGaborFrame:
    def __init__(self, nt: int, dt: float, fmin: float = 3.0, fmax: float = 60.0,
                 voices: int = 4, sigma: float | None = None, pad_sigmas: float = 6.0):
        self.nt, self.dt, self.voices = nt, dt, voices
        self.sigma = sigma = (1.0 / voices) if sigma is None else sigma
        nsc = 1 + int(np.floor(voices * np.log2(fmax / fmin) + 1e-9))
        fs = fmax * 2.0 ** (-np.arange(nsc) / voices)
        self.centres = np.concatenate([[fs[-1] * 2 ** (-1 / voices)], fs[::-1],
                                       [fs[0] * 2 ** (1 / voices)]])       # L, scales up, H
        self.labels = ["L"] + [f"{c:.3g}Hz" for c in fs[::-1]] + ["H"]
        sig_t = 1.0 / (2 * np.pi * fs[-1] * sigma * np.log(2))
        self.pad = int(np.ceil(pad_sigmas * sig_t / dt))
        self.nfft = next_fast_len(nt + 2 * self.pad)
        self.nf = self.nfft // 2 + 1
        f = np.arange(self.nf) / (self.nfft * dt)
        l2 = np.log2(np.maximum(f, 1e-12 * fs[-1]))
        # residuals: the same Gaussians continued on the log lattice beyond the band
        # (smooth plateaus, no kink at the band edges), down to ~DC and up past Nyquist
        g = lambda c: np.exp(-(l2 - np.log2(c)) ** 2 / (2 * sigma ** 2))
        nlo = int(np.ceil(voices * np.log2(fs[-1] / (0.25 / (self.nfft * dt))))) + 1
        nhi = int(np.ceil(voices * np.log2(4 * (0.5 / dt) / fs[0]))) + 1
        lo = sum(g(fs[-1] * 2.0 ** (-n / voices)) ** 2 for n in range(1, nlo + 1))
        hi = sum(g(fs[0] * 2.0 ** (n / voices)) ** 2 for n in range(1, nhi + 1))
        lo[0] = np.max(lo)                                # DC: the plateau value
        G = [np.sqrt(lo)] + [g(c) for c in fs[::-1]] + [np.sqrt(hi)]
        G = np.array(G)
        G[1:, 0] = 0.0                                   # DC only in the low-pass residual
        Q = np.sum(G ** 2, axis=0)
        band = (f > fs[-1]) & (f < fs[0])
        self.q_ripple = float(Q[band].max() / Q[band].min() - 1) if band.any() else 0.0
        self.psi = G / np.sqrt(Q)                        # [K, nf], sum psi^2 = 1
        h = np.full(self.nf, 2.0)
        h[0] = 1.0
        if self.nfft % 2 == 0:
            h[-1] = 1.0
        self.coef = np.sqrt(h) * self.psi                # analysis / synthesis multipliers

    @property
    def nbands(self) -> int:
        return len(self.psi)

    def analysis(self, x: np.ndarray) -> np.ndarray:
        """[..., nt] real -> [K, ..., nfft] complex (zero-padded at the end)."""
        X = np.fft.rfft(np.asarray(x, np.float64), self.nfft, axis=-1)
        Z = np.zeros((self.nbands,) + X.shape[:-1] + (self.nfft,), complex)
        Z[..., :self.nf] = self.coef.reshape((self.nbands,) + (1,) * (X.ndim - 1) + (self.nf,)) * X
        return np.fft.ifft(Z, axis=-1)

    def synthesis(self, W: np.ndarray, crop: bool = True) -> np.ndarray:
        """[K, ..., nfft] complex -> [..., nt] real (adjoint of :meth:`analysis`)."""
        F = np.fft.fft(W, axis=-1)[..., :self.nf]
        c = self.coef.reshape((self.nbands,) + (1,) * (W.ndim - 2) + (self.nf,))
        Z = np.zeros(W.shape[1:], complex)
        Z[..., :self.nf] = np.sum(c * F, axis=0)
        y = np.real(np.fft.ifft(Z, axis=-1))
        return y[..., :self.nt] if crop else y


class Frame2D:
    """Interface of the 2D frames used by the curvelet steps (docs/THEORY.md 12.1).

    ``analysis(x)`` [ntr, nt] -> coefficients [nw, ...]; ``synthesis(c)`` is its adjoint
    and, for a tight frame, its inverse; ``layout`` describes each coefficient block
    (wedge): scale, angle index, dip_deg (signed orientation of the events it holds on
    the normalised grid, 0 = flat, +-45 = one sample per trace), r (normalised radial
    centre) and whether coefficients are complex. Backends must pass the tight-frame,
    adjoint and reconstruction tests.
    """

    shape: tuple
    layout: list

    def analysis(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def synthesis(self, c: np.ndarray, crop: bool = True) -> np.ndarray:
        raise NotImplementedError

    def analysis_padded(self, y: np.ndarray) -> np.ndarray:
        """Adjoint of ``synthesis(crop=False)`` (on the padded plane)."""
        raise NotImplementedError

    def pad(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, np.float64)


class WedgeFrame(Frame2D):
    """Curvelet-like wedge frame (see module docstring). ``complex_=True`` keeps the
    half-plane k_t >= 0 with weights h2 (1 on k_t = 0 / Nyquist, 2 elsewhere):
    analytic-in-time complex coefficients, still a tight frame (THEORY.md 12.2)."""

    def __init__(self, shape, nscales: int = 4, nangles: int = 8, pad: float = 1.25,
                 complex_: bool = False):
        ntr, nt = shape
        self.shape = (ntr, nt)
        self.complex = complex_
        self.nx = next_fast_len(int(np.ceil(pad * ntr)))
        self.nt2 = next_fast_len(int(np.ceil(pad * nt)))
        kx = np.fft.fftfreq(self.nx) * 2.0                       # [-1, 1)
        kt = np.fft.rfftfreq(self.nt2) * 2.0                     # [0, 1]
        KX, KT = np.meshgrid(kx, kt, indexing="ij")
        r = np.hypot(KX, KT)
        theta = np.mod(np.arctan2(KX, KT), np.pi)                # orientation mod pi
        centres = 0.7 * 2.0 ** (np.arange(nscales) - (nscales - 1))
        R = _partition(np.log2(np.maximum(r, 1e-9)), np.log2(centres))
        wins, layout = [], []
        for j in range(nscales):
            if j == 0:
                wins.append(np.sqrt(R[0]))
                layout.append({"scale": 0, "angle": 0, "dip_deg": None, "r": 0.0,
                               "complex": complex_})
                continue
            na = nangles * 2 ** ((j - 1) // 2)
            step = np.pi / na
            for l in range(na):
                d = np.mod(theta - l * step + np.pi / 2, np.pi) - np.pi / 2
                A = np.where(np.abs(d) < step, np.cos(0.5 * np.pi * d / step) ** 2, 0.0)
                wins.append(np.sqrt(R[j] * A))
                th = np.rad2deg(l * step)
                layout.append({"scale": j, "angle": l, "dip_deg": th if th <= 90 else th - 180,
                               "r": float(centres[j]), "complex": complex_})
        W2 = np.stack(wins).astype(np.float64) ** 2             # [nw, nx, nt2//2+1]
        if self.nt2 % 2 == 0:
            # time-Nyquist column: (kx, Nyq) and (-kx, Nyq) are the same real-signal
            # sample, so the windows must agree there (irfft2 needs W(kx) = W(-kx));
            # averaging the squared windows over the pair keeps sum W^2 = 1
            neg = (-np.arange(self.nx)) % self.nx
            W2[:, :, -1] = 0.5 * (W2[:, :, -1] + W2[:, neg, -1])
        self.windows = np.sqrt(W2)
        self.labels = [(w["scale"], w["angle"]) for w in layout]
        self.layout = layout
        self.nf = self.nt2 // 2 + 1
        if complex_:
            h = np.full(self.nf, 2.0)
            h[0] = 1.0
            if self.nt2 % 2 == 0:
                h[-1] = 1.0
            self.cwin = np.sqrt(h)[None, None, :] * self.windows

    @property
    def nwedges(self) -> int:
        return len(self.windows)

    def pad(self, x):
        out = np.zeros((self.nx, self.nt2))
        out[:self.shape[0], :self.shape[1]] = x
        return out

    _pad = pad

    def analysis_padded(self, y: np.ndarray) -> np.ndarray:
        F = np.fft.rfft2(np.asarray(y, np.float64))
        if not self.complex:
            return np.fft.irfft2(self.windows * F[None], s=(self.nx, self.nt2), axes=(1, 2))
        Z = np.zeros((self.nwedges, self.nx, self.nt2), complex)
        Z[..., :self.nf] = self.cwin * F[None]
        return np.fft.ifft2(Z, axes=(1, 2))

    def analysis(self, x: np.ndarray) -> np.ndarray:
        """[ntr, nt] -> [nw, nx, nt2] (real, or complex in complex mode)."""
        return self.analysis_padded(self.pad(np.asarray(x, np.float64)))

    def synthesis(self, c: np.ndarray, crop: bool = True) -> np.ndarray:
        """[nw, nx, nt2] -> [ntr, nt] (or the padded plane with ``crop=False``)."""
        if not self.complex:
            F = np.sum(self.windows * np.fft.rfft2(c, axes=(1, 2)), axis=0)
            y = np.fft.irfft2(F, s=(self.nx, self.nt2))
        else:
            F = np.fft.fft2(c, axes=(1, 2))[..., :self.nf]
            Z = np.zeros((self.nx, self.nt2), complex)
            Z[:, :self.nf] = np.sum(self.cwin * F, axis=0)
            y = np.real(np.fft.ifft2(Z))
        return y[:self.shape[0], :self.shape[1]] if crop else y
