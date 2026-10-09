"""The surface-multiple operator A in M = P A P (2D, free surface R = -1).

Exact 2D relation (verified against an analytic image-method water layer in
tests/test_predict.py): with data P = S(f) * G_fs, where S is the point-source
signature at depth d (monopole, pressure receivers at depth d) and G_fs the 2D
Green's function with free surface, the surface-related multiples are

    P - P0 = P0 A P,
    A(f, kx) = -dx * 2 i kz / ( S(f) * [2 i sin(kz d)]^2 ),   kz = sqrt(k^2 - kx^2),

applied along the inner (surface) coordinate of the right-hand factor.
Origin of the terms:

* ``-1``: free-surface reflection coefficient.
* ``dx``: discretisation of the surface integral (shot spacing).
* ``2 i kz``: 2D Rayleigh/dipole factor: G(mirror path) = 2 i kz * integral(G G dx).
  This is the full i*omega of a true 2D experiment, NOT the 3D->2D sqrt(i omega).
* ``[2 i sin(kz d)]^2``: receiver ghost of the left leg and source ghost of the
  right leg at the surface point. It must be the surface-referenced (symmetric)
  form; the causal form (1 - exp(-2 i kz d)) shifts the prediction by 2d/c = 10 ms.
* ``S``: wavelet in data units (with numpy's DFT convention), calibrated from the
  direct-wave model ``shotwat`` against the analytic 2D direct field
  G(h) - G(sqrt(h^2 + 4 d^2)), or a Ricker with that calibrated scale.

The vertical-incidence form replaces kz by k (a scalar per frequency); it
under-predicts amplitudes at offset (about -10 % at 1 km, -30..40 % at 2.5 km
for a 450 m water layer) and leaves that to the adaptive subtraction.

Stabilisation: 1/D -> conj(D) / (|D|^2 + eps * max|D|^2), D = S * ghost^2 / kz-term.
A band taper (trapezoid f1 < f2 < f3 < f4) multiplies A.
"""

from __future__ import annotations

import numpy as np
from scipy.special import hankel2

from .. import spectral
from ..wavelet import ricker_spectrum


def green2d(r, f, c: float = 1500.0) -> np.ndarray:
    """2D causal Green's function, numpy sign convention (delay -> exp(-i w t)):
    G = -(i/4) H0^(2)(w r / c); zero at f = 0."""
    r = np.asarray(r, float)
    f = np.asarray(f, float)
    w = 2 * np.pi * f
    with np.errstate(all="ignore"):
        g = -0.25j * hankel2(0, w * r / c)
    return np.where(f > 0, g, 0)


def green3d(r, f, c: float = 1500.0) -> np.ndarray:
    """3D causal Green's function exp(-i w r / c) / (4 pi r), numpy sign convention."""
    r = np.asarray(r, float)
    f = np.asarray(f, float)
    with np.errstate(all="ignore"):
        g = np.exp(-2j * np.pi * f * r / c) / (4 * np.pi * r)
    return np.where(f > 0, g, 0)


def correction_25d(traces: np.ndarray, dt: float, v: float, t0: float = 0.0,
                   nfft: int | None = None) -> np.ndarray:
    """2.5D correction of a 2D surface sum applied to 3D (point-source) data.

    Stationary phase over the unsampled crossline coordinate gives, per surface
    bounce, sqrt(2 pi sigma / k) exp(-i pi/4) = sqrt(2 pi sigma c) (i w)^(-1/2) with
    sigma = r1 r2 / (r1 + r2) ~ v t / 4 (equal legs; exact for a water-layer multiple
    at zero offset). Applied along the last (time) axis."""
    x = np.asarray(traces, np.float64)
    nt = x.shape[-1]
    n = nfft or int(2 ** np.ceil(np.log2(2 * nt)))
    w = 2 * np.pi * np.fft.rfftfreq(n, dt)
    F = np.zeros_like(w, dtype=complex)
    F[1:] = 1.0 / np.sqrt(1j * w[1:])
    y = np.fft.irfft(np.fft.rfft(x, n=n, axis=-1) * F, n=n, axis=-1)[..., :nt]
    t = t0 + dt * np.arange(nt)
    return y * np.sqrt(2 * np.pi * (v * np.clip(t, 0, None) / 4) * v)


def _depths(depth) -> tuple[float, float]:
    """``depth`` is a float (source = receiver depth) or (source, receiver)."""
    if np.ndim(depth) == 0:
        return float(depth), float(depth)
    ds, dr = depth
    return float(ds), float(dr)


def direct_field(h, f, depth, c: float = 1500.0, ghosts: bool = True,
                 dim: int = 2) -> np.ndarray:
    """Pressure at receiver depth dr from a unit point source at depth ds, offset h,
    with the free-surface image: G(sqrt(h^2 + (ds-dr)^2)) - G(sqrt(h^2 + (ds+dr)^2)).
    ``depth`` = d or (ds, dr). ``ghosts=False``: no image (deghosted data). Broadcasts."""
    ds, dr = _depths(depth)
    h = np.asarray(h, float)
    G = green2d if dim == 2 else green3d
    g = G(np.hypot(h, ds - dr), f, c)
    return g - G(np.hypot(h, ds + dr), f, c) if ghosts else g


def band_taper(freqs, corners) -> np.ndarray:
    f1, f2, f3, f4 = corners
    f = np.asarray(freqs, float)
    up = np.clip((f - f1) / max(f2 - f1, 1e-12), 0, 1)
    dn = np.clip((f4 - f) / max(f4 - f3, 1e-12), 0, 1)
    return (0.5 - 0.5 * np.cos(np.pi * up)) * (0.5 - 0.5 * np.cos(np.pi * dn))


def calibrate_source(direct: np.ndarray, offsets, dt: float, nfft: int, bins: np.ndarray,
                     depth, c: float = 1500.0, ricker_f0: float | None = 18.0,
                     band=(8.0, 50.0), max_offset: float = 1000.0,
                     ghosts: bool = True, dim: int = 2) -> dict:
    """Estimate the source signature in data units from the direct wave.

    ``direct`` [nchan, nt] is the direct wave in data units (0.5e6 * shotwat).
    Returns the per-frequency complex estimate S_est(f) on ``bins``, the Ricker
    scale s (S = s * R(f), least squares over ``band``), a delay estimate from the
    phase slope of S_est / R, and the relative misfit of each model.
    """
    offsets = np.asarray(offsets, float)
    sel = np.flatnonzero(np.abs(offsets) <= max_offset)
    if sel.size == 0:
        raise ValueError("no offsets within calibration max_offset")
    freqs = np.fft.rfftfreq(nfft, dt)[bins]
    D = spectral.to_freq(direct[sel], nfft, bins)                    # [h, f]
    Gm = direct_field(offsets[sel][:, None], freqs[None, :], depth, c, ghosts, dim)
    num = np.sum(np.conj(Gm) * D, axis=0)
    den = np.sum(np.abs(Gm) ** 2, axis=0)
    S_est = np.where(den > 0, num / np.where(den > 0, den, 1), 0)
    inb = (freqs >= band[0]) & (freqs <= band[1])
    if ricker_f0 is None:
        # no peak frequency given: |R(f)| ~ f^2 exp(-f^2/f0^2) peaks at f = f0, so take
        # the peak of the estimated signature in the calibration band
        ricker_f0 = float(freqs[inb][np.argmax(np.abs(S_est[inb]))])
    R = ricker_spectrum(freqs, ricker_f0)
    RG = R[None, :] * Gm
    s = float(np.real(np.sum(np.conj(RG[:, inb]) * D[:, inb])) / np.sum(np.abs(RG[:, inb]) ** 2))
    mis_est = float(np.linalg.norm((S_est[None] * Gm - D)[:, inb]) / np.linalg.norm(D[:, inb]))
    mis_rk = float(np.linalg.norm((s * RG - D)[:, inb]) / np.linalg.norm(D[:, inb]))
    ph = np.unwrap(np.angle(S_est[inb] / R[inb]))
    w = np.abs(S_est[inb])
    slope = np.polyfit(2 * np.pi * freqs[inb], ph, 1, w=w)[0] if inb.sum() > 2 else 0.0
    return {"freqs": freqs, "S_est": S_est, "ricker_scale": s, "ricker_f0": ricker_f0,
            "delay_s": float(-slope), "misfit_estimated": mis_est, "misfit_ricker": mis_rk,
            "band": list(band), "offsets_used": [float(offsets[sel].min()),
                                                 float(offsets[sel].max())]}


def _stab_inverse(D: np.ndarray, eps) -> np.ndarray:
    """conj(D) / (|D|^2 + eps max|D|^2); ``eps`` a scalar or an array broadcast with D."""
    p = np.abs(D) ** 2
    return np.conj(D) / (p + np.asarray(eps) * p.max())


def ghost_sym(kz, depth: float) -> np.ndarray:
    """Surface-referenced ghost 2 i sin(kz d) (see module docstring)."""
    return 2j * np.sin(np.asarray(kz) * depth)


def vertical_operator(freqs, S, depth, dx: float, c: float = 1500.0,
                      eps: float = 1e-3, band=(2, 5, 55, 60), dipole: bool = True,
                      ghosts: bool = True) -> np.ndarray:
    """A(f) under vertical incidence (kz = k). ``depth`` = d or (source, receiver).
    ``ghosts=False`` for deghosted data: A = -dx 2ik / S."""
    ds, dr = _depths(depth)
    k = 2 * np.pi * np.asarray(freqs, float) / c
    D = np.asarray(S) * (ghost_sym(k, ds) * ghost_sym(k, dr) if ghosts else 1.0)
    num = 2j * k if dipole else np.ones_like(k)
    return -dx * num * _stab_inverse(D, eps) * band_taper(freqs, band)


def kx_axis(n_inner: int, dx: float, pad: int = 2) -> np.ndarray:
    nk = int(spectral.nfft_for(n_inner, pad))
    return 2 * np.pi * np.fft.fftfreq(nk, dx)


def grazing_weight(freqs, kx, c: float, taper) -> np.ndarray:
    """Angular taper [nf, nkx] at the bounce point: 1 for theta <= theta1, cosine to 0 at
    theta2, 0 beyond theta2 and in the evanescent region; theta = asin(c |kx| / omega).
    ``taper`` = (theta1, theta2) in degrees."""
    t1, t2 = np.deg2rad(taper[0]), np.deg2rad(taper[1])
    k = 2 * np.pi * np.asarray(freqs, float)[:, None] / c
    s = np.abs(np.asarray(kx))[None, :] / np.where(k > 0, k, np.inf)
    th = np.arcsin(np.clip(s, 0.0, 1.0))
    x = np.clip((th - t1) / max(t2 - t1, 1e-12), 0.0, 1.0)
    w = 0.5 + 0.5 * np.cos(np.pi * x)
    return np.where(s < 1.0, w, 0.0)


def kx_operator(freqs, kx, S, depth, dx: float, c: float = 1500.0,
                eps: float = 1e-3, band=(2, 5, 55, 60), dipole: bool = True,
                ghosts: bool = True, grazing_taper=None, grazing_eps: float | None = None
                ) -> np.ndarray:
    """A(f, kx); evanescent region (|kx| >= k) set to zero. ``depth`` = d or
    (source, receiver): the left leg's receiver ghost and the right leg's source ghost.

    ``grazing_taper`` (theta1, theta2) degrees: A is multiplied by a cosine taper from
    1 at theta1 to 0 at theta2 (soft instead of the hard evanescent cut);
    ``grazing_eps``: the deghosting epsilon rises from ``eps`` (theta <= theta1) to
    ``grazing_eps`` (theta >= theta2) along the same ramp. Below theta1 A is unchanged."""
    ds, dr = _depths(depth)
    k = 2 * np.pi * np.asarray(freqs, float)[:, None] / c
    kx = np.asarray(kx)[None, :]
    prop = kx**2 < k**2
    kz = np.sqrt(np.where(prop, k**2 - kx**2, 0.0))
    D = np.asarray(S)[:, None] * (ghost_sym(kz, ds) * ghost_sym(kz, dr) if ghosts
                                  else np.ones_like(kz))
    num = 2j * kz if dipole else np.ones_like(kz)
    w = grazing_weight(freqs, kx[0], c, grazing_taper) if grazing_taper is not None else None
    e = eps
    if grazing_eps is not None and w is not None:
        e = eps + (grazing_eps - eps) * (1.0 - w)          # eps below theta1, grazing_eps above
    A = -dx * num * _stab_inverse(np.where(prop, D, 0), e)
    if w is not None:
        A = A * w
    return np.where(prop, A, 0) * band_taper(freqs, band)[:, None]


def antialias_mask(freqs, kx, dx: float, c: float = 1500.0, taper: float = 0.1) -> np.ndarray:
    """Spatial anti-alias mask for the surface sum, [f, kx].

    With surface sampling dx, energy with true |kx| in (pi/dx, k] (near-horizontal
    propagation above f = c / (2 dx), 30 Hz for 25 m) is folded to
    |kx| in [2 pi/dx - k, pi/dx), i.e. inside the propagating band, where the
    operator would treat it as genuine steep energy and sum it coherently
    (flat stripes in a laterally invariant model). The mask keeps
    |kx| < kmax(f) = min(k, 2 pi/dx - k), with a cosine roll-off of
    ``taper * pi/dx`` inside kmax. Below c / (2 dx) it only removes the evanescent
    part, which the operator zeroes anyway.
    """
    k = 2 * np.pi * np.asarray(freqs, float)[:, None] / c
    kmax = np.clip(np.minimum(k, 2 * np.pi / dx - k), 0.0, None)
    w = max(taper * np.pi / dx, 1e-12)
    ak = np.abs(np.asarray(kx, float))[None, :]
    x = np.clip((kmax - ak) / w, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)
