""""Do no harm" acceptance gate for adaptive steps, at the oracle level L0.

Each step is run with the TRUE multiples as its model (the answer is then already
exact). A step that is safe to chain must leave it (almost) unchanged:

* residual multiples rms(demult - gh) / rms(mult) <= input + ``max_residual_increase``
  (the input residual is 0 at L0, so this bounds the damage directly);
* E(demult) / E(gh) >= ``min_e_ratio`` (no primary energy removed);
* effective gain of the step ~ 1: median |g| within ``gain_tolerance`` of 1 and median
  |arg g| <= ``max_phase_deg``.

Effective gain (step-agnostic): with A(.) the analytic signal along time,

    g(x, t) = <A(matched) conj(A(M))>_w / <|A(M)|^2>_w,

a Hann-weighted local average (``window_s`` x ``window_traces``), reported as
model-energy-weighted percentiles below the QC mute. It is 1 where the step passes the
model through and differs from 1 where it changes it.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert

from .safeguards import WindowAverage, odd_length

QUANTILES = (5, 25, 50, 75, 95)


def _wq(v, w, qs=QUANTILES):
    v, w = np.ravel(v), np.ravel(w)
    if w.sum() <= 0:
        return [float("nan")] * len(qs)
    o = np.argsort(v)
    cw = np.cumsum(w[o]) / w.sum()
    return [float(v[o][min(np.searchsorted(cw, q / 100.0), len(v) - 1)]) for q in qs]


class GainAccumulator:
    """Effective-gain samples over several gathers (subsampled for the percentiles)."""

    def __init__(self, dt: float, window_s: float = 0.25, window_traces: int = 9, stride: int = 7):
        self.dt, self.window_s, self.window_traces, self.stride = dt, window_s, window_traces, stride
        self.g, self.w = [], []

    def add(self, matched, M, mask) -> None:
        ntr, nt = np.shape(M)
        am = hilbert(np.asarray(matched, np.float64), axis=-1)
        aM = hilbert(np.asarray(M, np.float64), axis=-1)
        av = WindowAverage((ntr, nt), odd_length(self.window_s / self.dt, 3, 2 * nt - 1),
                           odd_length(self.window_traces, 1, 2 * ntr - 1))
        E = np.maximum(av(np.abs(aM) ** 2), 0.0)
        g = np.where(E > 0, av(am * np.conj(aM)) / np.where(E > 0, E, 1.0), 1.0)
        w = E * np.asarray(mask, float)
        self.g.append(g[:, ::self.stride].ravel())
        self.w.append(w[:, ::self.stride].ravel())

    def summary(self) -> dict:
        g, w = np.concatenate(self.g), np.concatenate(self.w)
        return {"gain_abs_q": _wq(np.abs(g), w), "phase_deg_q": _wq(np.rad2deg(np.angle(g)), w),
                "quantiles": list(QUANTILES)}


def qc_sums(fs, gh, mult, matched, W) -> np.ndarray:
    """[E(demult - gh), E(mult), x(demult, gh), E(demult), E(gh)] of muted traces."""
    fs, gh, mu = (np.asarray(a, np.float64) * W for a in (fs, gh, mult))
    dm = fs - np.asarray(matched, np.float64) * W
    return np.array([np.sum((dm - gh) ** 2), np.sum(mu ** 2), np.sum(dm * gh), np.sum(dm ** 2),
                     np.sum(gh ** 2)])


def metrics(S, min_gh_fraction: float = 1e-3) -> dict:
    """Residual and primary-damage metrics. When the primaries carry less than
    ``min_gh_fraction`` of the multiple energy below the mute (e.g. a fixture whose
    primaries are all above it), E/gh and corr are undefined (nan), not trivially met."""
    e_res, e_mult, x, e_d, e_gh = S
    gh_ok = e_gh > min_gh_fraction * e_mult and e_d > 0
    return {"residual": float(np.sqrt(e_res / e_mult)) if e_mult > 0 else float("nan"),
            "corr_gh": float(x / np.sqrt(e_d * e_gh)) if gh_ok else float("nan"),
            "E_ratio_gh": float(e_d / e_gh) if gh_ok else float("nan")}


def verdict(m_in: dict, m_out: dict, gains: dict, max_residual_increase: float = 0.05,
            min_e_ratio: float = 0.96, gain_tolerance: float = 0.05,
            max_phase_deg: float = 5.0) -> dict:
    """Pass / fail of the gate with the failed criteria."""
    med_g = gains["gain_abs_q"][QUANTILES.index(50)]
    med_p = gains["phase_deg_q"][QUANTILES.index(50)]
    fails = []
    if not m_out["residual"] <= m_in["residual"] + max_residual_increase:
        fails.append(f"residual {m_out['residual']:.3f} > input {m_in['residual']:.3f} + "
                     f"{max_residual_increase}")
    if np.isnan(m_out["E_ratio_gh"]):
        notes = ["E/gh not applicable (no primary energy below the mute)"]
    else:
        notes = []
        if not m_out["E_ratio_gh"] >= min_e_ratio:
            fails.append(f"E/gh {m_out['E_ratio_gh']:.3f} < {min_e_ratio}")
    if not abs(med_g - 1.0) <= gain_tolerance:
        fails.append(f"median |gain| {med_g:.3f} not within {gain_tolerance} of 1")
    if not abs(med_p) <= max_phase_deg:
        fails.append(f"median phase {med_p:.1f} deg beyond {max_phase_deg}")
    return {"pass": not fails, "fails": fails, "notes": notes}
