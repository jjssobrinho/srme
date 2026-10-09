"""Error-based QC: what the matched (or raw) multiple model gets wrong, measured
against the references. Needs ``mult`` and ``gh`` (fs = gh + mult exactly in the
synthetics), so that for any matched model

    P_est - gh = -(M_matched - mult) = -E:

the subtraction error IS the model error. Outputs look cleaner after aggressive
subtraction even when primaries are damaged; errors do not hide that.

Per (time bin x offset bin), accumulated shot by shot (streaming, one gather at a time)
from six sums of muted traces:

    ee = <E,E>, eg = <E,gh>, gg = <gh,gh>, mm = <M,M>, mx = <M,mult>, xx = <mult,mult>

* error ratio      rms(E) / rms(mult)                 = sqrt(ee / xx)
* leakage          corr(E, gh)                        = eg / sqrt(ee gg)   (> 0: primaries in the model)
* leaked energy    energy of the projection of E on gh, relative to the multiples
                   = eg^2 / (gg xx)
* amplitude ratio  rms(M) / rms(mult)                 = sqrt(mm / xx)
* LS gain          <M, mult> / <mult, mult>           = mx / xx        (< 1 under-, > 1 over-matching)

The same maps are computed for each raw prediction (before adaptation), separating
prediction errors from adaptation errors. Ratios of summed sums can be aggregated over
any group of shots, bins or focus windows, and compared pairwise with the block
bootstrap of :mod:`srme.qc.paired`.
"""

from __future__ import annotations

import numpy as np

KEYS = ("ee", "eg", "gg", "mm", "mx", "xx")


def gather_sums(M, mult, gh, W, tmask, bmask) -> np.ndarray:
    """[6, nwin, nband] sums of one gather [nchan, nt]; W the mute weights."""
    M = np.asarray(M, np.float64) * W
    x = np.asarray(mult, np.float64) * W
    gh = np.asarray(gh, np.float64) * W
    E = M - x
    tm, bm = tmask.astype(float), bmask.astype(float)
    prods = (E * E, E * gh, gh * gh, M * M, M * x, x * x)
    return np.stack([np.einsum("ct,wt,bc->wb", p, tm, bm) for p in prods])


def _div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)


def metrics(S) -> dict:
    """Metrics from summed sums S[6, ...] (any trailing shape)."""
    ee, eg, gg, mm, mx, xx = (np.asarray(S[i], float) for i in range(6))
    return {"error_ratio": np.sqrt(_div(ee, xx)),
            "leak_corr": _div(eg, np.sqrt(ee * gg)),
            "leak_energy": _div(eg * eg, gg * xx),
            "amp_ratio": np.sqrt(_div(mm, xx)),
            "ls_gain": _div(mx, xx)}


METRIC_FNS = {   # for the paired bootstrap: functions of {key: summed value}
    "error_ratio": lambda s: float(np.sqrt(s["ee"] / s["xx"])) if s["xx"] > 0 else np.nan,
    "leak_corr": lambda s: float(s["eg"] / np.sqrt(s["ee"] * s["gg"])) if s["ee"] * s["gg"] > 0 else np.nan,
    "leak_energy": lambda s: float(s["eg"] ** 2 / (s["gg"] * s["xx"])) if s["gg"] * s["xx"] > 0 else np.nan,
    "ls_gain": lambda s: float(s["mx"] / s["xx"]) if s["xx"] > 0 else np.nan,
}


def common_clip(arrays, percentile: float = 99.0) -> float:
    """ONE clip for a set of error panels: percentile of |E| over all of them."""
    v = np.concatenate([np.abs(np.asarray(a, float)).ravel() for a in arrays])
    v = v[v > 0]
    c = float(np.percentile(v, percentile)) if v.size else 1.0
    return c if c > 0 else 1.0
