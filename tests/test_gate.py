"""Do-no-harm gate (srme/adapt/gate.py): effective gain, metrics and verdict."""

import numpy as np
import pytest
from scipy.signal import hilbert

from srme.adapt import gate

DT = 0.004


def test_effective_gain_identity_and_known_rotation(rng):
    M = np.cumsum(rng.standard_normal((20, 400)), axis=1)
    M -= M.mean(axis=1, keepdims=True)
    acc = gate.GainAccumulator(DT)
    acc.add(M, M, np.ones_like(M))
    s = acc.summary()
    assert np.allclose(s["gain_abs_q"], 1.0) and np.allclose(s["phase_deg_q"], 0.0, atol=1e-6)
    rot = np.real(0.8 * np.exp(1j * np.deg2rad(25.0)) * hilbert(M, axis=-1))
    acc = gate.GainAccumulator(DT)
    acc.add(rot, M, np.ones_like(M))
    s = acc.summary()
    assert s["gain_abs_q"][2] == pytest.approx(0.8, abs=0.02)
    assert s["phase_deg_q"][2] == pytest.approx(25.0, abs=1.0)


def test_verdict_flags_each_criterion():
    ok_g = {"gain_abs_q": [0.9, 1.0, 1.0, 1.0, 1.1], "phase_deg_q": [-3, 0, 0, 0, 3]}
    m_in = {"residual": 0.0, "corr_gh": 1.0, "E_ratio_gh": 1.0}
    assert gate.verdict(m_in, {"residual": 0.02, "corr_gh": 1.0, "E_ratio_gh": 0.99}, ok_g)["pass"]
    v = gate.verdict(m_in, {"residual": 0.3, "corr_gh": 0.9, "E_ratio_gh": 0.7},
                     {"gain_abs_q": [0.5, 0.8, 0.85, 0.9, 1.2], "phase_deg_q": [-30, 10, 12, 14, 30]})
    assert not v["pass"] and len(v["fails"]) == 4
    nan_e = gate.verdict(m_in, {"residual": 0.01, "corr_gh": np.nan, "E_ratio_gh": np.nan}, ok_g)
    assert nan_e["pass"] and "not applicable" in nan_e["notes"][0]


def test_metrics_without_primary_energy_are_nan():
    m = gate.metrics(np.array([1e-4, 1.0, 0.0, 1e-9, 1e-9]))
    assert m["residual"] == pytest.approx(0.01) and np.isnan(m["E_ratio_gh"])
