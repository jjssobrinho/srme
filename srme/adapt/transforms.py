"""Tight frames used by the transform-domain steps (NumPy only).

FilterBank (1D, along time) — analytic, log-spaced bands
--------------------------------------------------------
Band responses Psi_j(|f|) >= 0 with sum_j Psi_j^2 = 1 at every frequency: band
centres are geometric between ``fmin`` and ``fmax``; between two centres the
squared responses are cos^2 / sin^2 of the position in log-frequency; below
the first centre band 0 is 1, above the last centre the last band is 1.

    analysis:  c_j = ifft(Psi_j H X)       (H: analytic-signal mask, complex c_j)
    synthesis: x = Re sum_j ifft(Psi_j fft(c_j))

so synthesis(analysis(x)) = Re ifft(H X) = x exactly (zero padding to nfft
>= 2 nt avoids wrap-around; the record is cropped back).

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


class FilterBank:
    def __init__(self, nt: int, dt: float, nbands: int, fmin: float, fmax: float):
        self.nt = nt
        self.nfft = next_fast_len(2 * nt)
        f = np.abs(np.fft.fftfreq(self.nfft, dt))
        self.centres = np.geomspace(fmin, fmax, nbands) if nbands > 1 else np.array([fmin])
        u = np.log(np.maximum(f, 1e-12 * max(fmin, 1e-12)))
        self.psi = np.sqrt(_partition(u, np.log(self.centres)))      # [nb, nfft]
        h = np.zeros(self.nfft)
        h[0] = 1.0
        h[1:(self.nfft + 1) // 2] = 2.0
        if self.nfft % 2 == 0:
            h[self.nfft // 2] = 1.0
        self.h = h

    def analysis(self, x: np.ndarray) -> np.ndarray:
        """[..., nt] real -> [nb, ..., nfft] complex."""
        X = np.fft.fft(np.asarray(x, np.float64), self.nfft, axis=-1) * self.h
        return np.stack([np.fft.ifft(X * p, axis=-1) for p in self.psi])

    def synthesis(self, c: np.ndarray) -> np.ndarray:
        """[nb, ..., nfft] complex -> [..., nt] real."""
        S = sum(np.fft.fft(c[j], axis=-1) * p for j, p in enumerate(self.psi))
        return np.real(np.fft.ifft(S, axis=-1))[..., :self.nt]


class WedgeFrame:
    def __init__(self, shape, nscales: int = 4, nangles: int = 8, pad: float = 1.25):
        ntr, nt = shape
        self.shape = (ntr, nt)
        self.nx = next_fast_len(int(np.ceil(pad * ntr)))
        self.nt2 = next_fast_len(int(np.ceil(pad * nt)))
        kx = np.fft.fftfreq(self.nx) * 2.0                       # [-1, 1)
        kt = np.fft.rfftfreq(self.nt2) * 2.0                     # [0, 1]
        KX, KT = np.meshgrid(kx, kt, indexing="ij")
        r = np.hypot(KX, KT)
        theta = np.mod(np.arctan2(KX, KT), np.pi)                # orientation mod pi
        centres = 0.7 * 2.0 ** (np.arange(nscales) - (nscales - 1))
        R = _partition(np.log2(np.maximum(r, 1e-9)), np.log2(centres))
        wins, labels = [], []
        for j in range(nscales):
            if j == 0:
                wins.append(np.sqrt(R[0]))
                labels.append((0, 0))
                continue
            na = nangles * 2 ** ((j - 1) // 2)
            step = np.pi / na
            for l in range(na):
                d = np.mod(theta - l * step + np.pi / 2, np.pi) - np.pi / 2
                A = np.where(np.abs(d) < step, np.cos(0.5 * np.pi * d / step) ** 2, 0.0)
                wins.append(np.sqrt(R[j] * A))
                labels.append((j, l))
        self.windows = np.stack(wins).astype(np.float64)        # [nw, nx, nt2//2+1]
        self.labels = labels

    @property
    def nwedges(self) -> int:
        return len(self.windows)

    def _pad(self, x):
        out = np.zeros((self.nx, self.nt2))
        out[:self.shape[0], :self.shape[1]] = x
        return out

    def analysis(self, x: np.ndarray) -> np.ndarray:
        """[ntr, nt] -> [nw, nx, nt2] real coefficients."""
        F = np.fft.rfft2(self._pad(np.asarray(x, np.float64)))
        return np.fft.irfft2(self.windows * F[None], s=(self.nx, self.nt2), axes=(1, 2))

    def synthesis(self, c: np.ndarray, crop: bool = True) -> np.ndarray:
        """[nw, nx, nt2] -> [ntr, nt] (or the padded plane with ``crop=False``)."""
        F = np.sum(self.windows * np.fft.rfft2(c, axes=(1, 2)), axis=0)
        y = np.fft.irfft2(F, s=(self.nx, self.nt2))
        return y[:self.shape[0], :self.shape[1]] if crop else y

    def analysis_padded(self, y: np.ndarray) -> np.ndarray:
        """Adjoint of ``synthesis(crop=False)`` on the padded plane."""
        F = np.fft.rfft2(y)
        return np.fft.irfft2(self.windows * F[None], s=(self.nx, self.nt2), axes=(1, 2))
