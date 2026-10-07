"""Analytic 2D water-layer survey (image method) — exact data with free-surface
multiples, without wave modelling.

Water layer of velocity c between a free surface (R = -1) at z = 0 and a flat
reflector at z = H with an angle-independent reflection coefficient R. Point
source and receivers at depth d. The field at offset h is a sum of 2D Green's
functions of image sources at z = 2nH +- d:

    z = 2nH + d : coefficient (-R)^n          (n >= 0),  (-1)^m R^m (z = -2mH + d)
    z = 2nH - d : coefficient R^n (-1)^(n-1)  (n >= 1),  (-1)^(m+1) R^m (z = -2mH - d)

|n| = 0 are the direct wave and its ghost; |n| <= 1 is the surface-multiple-free
data (primary with source and receiver ghosts); |n| >= 2 terms are surface
multiples (and their ghosts).
"""

from __future__ import annotations

import numpy as np

from ..predict.operator import green2d


def images(H: float, d: float, R: float, nmax: int) -> list[tuple[float, float, int]]:
    out = []
    for n in range(-nmax, nmax + 1):
        m = -n
        cp = (-R) ** n if n >= 0 else (-1) ** m * R**m
        cm = R**n * (-1) ** (n - 1) if n >= 1 else (-1) ** (m + 1) * R**m
        out.append((2 * n * H + d, cp, n))
        out.append((2 * n * H - d, cm, n))
    return out


def green3d(r, f, c: float = 1500.0) -> np.ndarray:
    """3D causal Green's function exp(-i w r / c) / (4 pi r), numpy sign convention."""
    r = np.asarray(r, float)
    f = np.asarray(f, float)
    return np.where(f > 0, np.exp(-2j * np.pi * f * r / c) / (4 * np.pi * r), 0)


def field(h, f, H=450.0, d=7.5, R=0.5, c=1500.0, part="all", nmax=30,
          dim: int = 2) -> np.ndarray:
    """Field for unit source at offsets ``h`` [nh] and frequencies ``f`` [nf] -> [nh, nf].
    part: all | direct (|n| = 0) | primaries (|n| = 1) | multiples (|n| >= 2).
    dim 2: line sources (2D experiment); dim 3: point sources, receivers on the line
    through the source (a 2D line over a laterally invariant 3D earth)."""
    h = np.asarray(h, float)[:, None]
    f = np.asarray(f, float)[None, :]
    out = np.zeros((h.shape[0], f.shape[1]), complex)
    for z, cf, n in images(H, d, R, nmax):
        a = abs(n)
        if (part == "direct" and a != 0) or (part == "primaries" and a != 1) or \
                (part == "multiples" and a < 2):
            continue
        g = green2d if dim == 2 else green3d
        out += cf * g(np.hypot(h, d - z), f, c)
    return out


def survey_traces(offsets, ns: int, dt: float, S_of_f, nfft: int = 2048, fmax: float = 80.0,
                  **kw) -> dict[str, np.ndarray]:
    # kw may include dim=3 (point sources) — passed to field()
    """Time traces [nh, ns] for each part, with source signature S(f) in DFT units."""
    f = np.fft.rfftfreq(nfft, dt)
    sel = np.flatnonzero((f > 0) & (f <= fmax))
    S = S_of_f(f[sel])
    out = {}
    for part in ("direct", "primaries", "multiples"):
        F = np.zeros((len(offsets), len(f)), complex)
        F[:, sel] = S[None, :] * field(offsets, f[sel], part=part, **kw)
        out[part] = np.fft.irfft(F, n=nfft, axis=-1)[:, :ns]
    return out


def write_survey(out_dir, nshot: int, nchan: int, ns: int, dt: float, s_true: float,
                 f0: float = 18.0, **kw) -> None:
    # kw: field() options, e.g. dim=3 for a point-source (real 2D line) survey
    """fs/gh/mult SU files + shotwat RSF for a 1D layer (all shots identical).
    gh = direct + primaries (with ghosts), mult = surface multiples, fs = gh + mult."""
    from ..io import rsf
    from ..wavelet import ricker_spectrum
    from . import synth
    offs = 150 + 25 * np.arange(nchan)
    tr = survey_traces(offs, ns, dt, lambda f: s_true * ricker_spectrum(f, f0), **kw)
    gh = tr["direct"] + tr["primaries"]
    hdr = synth.streamer_headers(nshot=nshot, nchan=nchan, ns=ns)
    rep = lambda a: np.tile(a, (nshot, 1)).astype(np.float32)
    synth.write(out_dir / "fs.su", hdr, rep(gh + tr["multiples"]))
    synth.write(out_dir / "gh.su", hdr, rep(gh))
    synth.write(out_dir / "mult.su", hdr, rep(tr["multiples"]))
    rsf.write_rsf(out_dir / "shotwat.rsf", (tr["direct"] / 0.5e6).astype(np.float32),
                  axes=[{"d": dt}, {"o": 1, "d": 1}])
