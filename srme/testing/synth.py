"""Small synthetic SU fixtures mimicking the campaign geometry (for tests/demos)."""

from __future__ import annotations

import numpy as np

from ..io import su


def streamer_headers(nshot: int = 8, nchan: int = 12, dx: float = 25.0,
                     off0: float = 150.0, sx0: float = 4000.0, shot_step: float = 25.0,
                     ns: int = 64, dt_us: int = 4000, scalco: int = 1,
                     scalel: int = -10, depth: float = 7.5,
                     cdp_divisor: float = 25.0) -> np.ndarray:
    """End-on streamer, receivers behind the source: gx = sx - offset."""
    n = nshot * nchan
    h = su.empty_headers(n)
    ishot = np.repeat(np.arange(nshot), nchan)
    ichan = np.tile(np.arange(nchan), nshot)
    sx = sx0 + shot_step * ishot
    off = off0 + dx * ichan
    gx = sx - off
    h["tracl"] = np.arange(1, n + 1)
    h["tracr"] = h["tracl"]
    h["fldr"] = ishot + 1
    h["tracf"] = ichan + 1
    h["offset"] = off.astype(np.int32)
    h["cdp"] = np.rint((sx + gx) / cdp_divisor).astype(np.int32)
    h["scalco"] = scalco
    h["scalel"] = scalel
    h["sx"] = su.encode_scaled(sx, scalco)
    h["gx"] = su.encode_scaled(gx, scalco)
    h["sdepth"] = su.encode_scaled(np.full(n, depth), scalel)
    h["gelev"] = su.encode_scaled(np.full(n, -depth), scalel)
    h["ns"] = ns
    h["dt"] = dt_us
    h["trid"] = 1
    return h


def random_data(n: int, ns: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, ns)).astype(np.float32)


def write(path, hdr: np.ndarray, data: np.ndarray, byteorder: str = "<") -> None:
    su.write_su(path, su.encode_headers(hdr, byteorder), data, byteorder=byteorder)
