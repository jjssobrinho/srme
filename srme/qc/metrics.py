"""QC metrics from accumulated sums (so they can be aggregated over any region).

For each (shot, time window, offset band) the stage accumulates energies and
cross products of muted traces; metrics for any group of shots are ratios of
summed sums:

* residual multiples   = rms(demult - gh) / rms(mult)
* primary damage       = corr(demult, gh) and energy ratio E(demult) / E(gh)
* prediction fidelity  = corr(matched, mult) (and corr(pred, mult))

corr(a, b) = sum(a b) / sqrt(sum(a^2) sum(b^2)) (zero lag, not mean-removed:
seismic traces are zero mean).
"""

from __future__ import annotations

import numpy as np


def corr(sab, saa, sbb):
    den = np.sqrt(np.asarray(saa, float) * np.asarray(sbb, float))
    return np.where(den > 0, np.asarray(sab, float) / np.where(den > 0, den, 1), np.nan)


def rms_ratio(e_num, e_den):
    e_den = np.asarray(e_den, float)
    return np.where(e_den > 0, np.sqrt(np.asarray(e_num, float) / np.where(e_den > 0, e_den, 1)),
                    np.nan)


def energy_ratio(e_a, e_b):
    e_b = np.asarray(e_b, float)
    return np.where(e_b > 0, np.asarray(e_a, float) / np.where(e_b > 0, e_b, 1), np.nan)


def window_masks(nt: int, dt: float, windows, t0: float = 0.0) -> np.ndarray:
    """Boolean [nwin, nt] for [tmin, tmax) windows (s)."""
    t = t0 + dt * np.arange(nt)
    return np.stack([(t >= a) & (t < b) for a, b in windows])


def band_masks(offsets, bands) -> np.ndarray:
    """Boolean [nband, nchan] for [hmin, hmax] offset bands (m, inclusive)."""
    h = np.abs(np.asarray(offsets, float))
    return np.stack([(h >= a) & (h <= b) for a, b in bands])


def gather_sums(a: np.ndarray, b: np.ndarray, tmask: np.ndarray, bmask: np.ndarray) -> np.ndarray:
    """sum over (channel in band, t in window) of a*b for one gather [nchan, nt]
    -> [nwin, nband]."""
    ab = np.asarray(a, np.float64) * np.asarray(b, np.float64)
    return np.einsum("ct,wt,bc->wb", ab, tmask.astype(float), bmask.astype(float))


def summarize(S: dict[str, np.ndarray], demult_keys=("demult",)) -> dict:
    """Metrics from summed sums (any shape, element-wise). Keys used:
    e_<ds> energies and x_<a>_<b> cross products."""
    out = {}
    for d in demult_keys:
        if f"e_{d}" not in S:
            continue
        out[d] = {
            "residual_multiples": rms_ratio(S[f"e_{d}_minus_gh"], S["e_mult"]).tolist(),
            "corr_with_gh": corr(S[f"x_{d}_gh"], S[f"e_{d}"], S["e_gh"]).tolist(),
            "energy_ratio_to_gh": energy_ratio(S[f"e_{d}"], S["e_gh"]).tolist(),
        }
    if "e_fs" in S and "e_mult" in S:
        out["input"] = {"residual_multiples": rms_ratio(S["e_fs_minus_gh"], S["e_mult"]).tolist()}
    for p in ("matched", "pred"):
        if f"x_{p}_mult" in S:
            out[f"{p}_fidelity"] = {"corr_with_mult": corr(S[f"x_{p}_mult"], S[f"e_{p}"],
                                                           S["e_mult"]).tolist()}
    return out
