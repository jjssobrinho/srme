"""Error-based QC (srme/qc/errors.py) and the paired bootstrap engine (srme/qc/paired.py)."""

import numpy as np
import pytest

from srme.qc import errors as em
from srme.qc import metrics as mt
from srme.qc import paired as pm

NC, NT = 12, 300


def refs(rng):
    """mult, gh and an independent signal n on DISJOINT time supports: inner products
    between them are exactly 0, so the expected metrics are exact."""
    mult, gh, n = (np.zeros((NC, NT)) for _ in range(3))
    mult[:, :100] = rng.standard_normal((NC, 100))
    gh[:, 100:200] = 0.7 * rng.standard_normal((NC, 100))
    n[:, 200:] = rng.standard_normal((NC, 100))
    return mult, gh, n


def one_bin(M, mult, gh):
    W = np.ones((NC, NT))
    tm = mt.window_masks(NT, 0.004, [[0.0, 10.0]])
    bm = np.ones((1, NC), bool)
    return {k: float(v[0, 0]) for k, v in em.metrics(em.gather_sums(M, mult, gh, W, tm, bm)).items()}


def test_known_leakage_fraction_is_recovered(rng):
    mult, gh, n = refs(rng)
    for alpha in (0.1, 0.3):
        m = one_bin(mult + alpha * gh, mult, gh)
        assert m["leak_corr"] == pytest.approx(1.0)                 # E = alpha gh exactly
        assert m["leak_energy"] == pytest.approx(alpha ** 2 * np.sum(gh ** 2) / np.sum(mult ** 2))
        assert m["ls_gain"] == pytest.approx(1.0) and m["error_ratio"] > 0
    alpha, beta = 0.3, 0.2                                        # leakage + unrelated error
    m = one_bin(mult + alpha * gh + beta * n, mult, gh)
    expect = alpha * np.sqrt(np.sum(gh ** 2)) / np.sqrt(alpha ** 2 * np.sum(gh ** 2) + beta ** 2 * np.sum(n ** 2))
    assert m["leak_corr"] == pytest.approx(expect)


def test_known_amplitude_error_is_recovered(rng):
    mult, gh, _ = refs(rng)
    for a in (0.8, 1.25):
        m = one_bin(a * mult, mult, gh)
        assert m["ls_gain"] == pytest.approx(a) and m["amp_ratio"] == pytest.approx(a)
        assert m["error_ratio"] == pytest.approx(abs(a - 1)) and m["leak_corr"] == pytest.approx(0.0)


def test_identity_gives_zero_error(rng):
    mult, gh, _ = refs(rng)
    m = one_bin(mult.copy(), mult, gh)
    assert m["error_ratio"] == 0.0 and m["ls_gain"] == pytest.approx(1.0) and m["leak_energy"] == 0.0


def test_common_clip_is_shared(rng):
    a, b = rng.standard_normal((5, 50)), 3 * rng.standard_normal((5, 50))
    c = em.common_clip([a, b], 99.0)
    assert c == pytest.approx(np.percentile(np.abs(np.concatenate([a.ravel(), b.ravel()])), 99.0))
    assert em.common_clip([np.zeros(4)]) == 1.0


def test_paired_bootstrap_engine(rng):
    n = 50
    xx = rng.uniform(1, 2, n)
    base = {"ee": 0.04 * xx, "xx": xx}
    per = {"a": base, "same": {k: v.copy() for k, v in base.items()},
           "better": {"ee": 0.5 * base["ee"], "xx": xx}}
    fn = {"error_ratio": lambda s: float(np.sqrt(s["ee"] / s["xx"]))}
    out = pm.bootstrap_diffs(per, ["a", "same", "better"], "a", fn, n_boot=300, block=5, seed=2)
    rows = {r["candidate"]: r for r in out["rows"]}
    assert rows["same"]["error_ratio"]["diff"] == 0 and rows["same"]["error_ratio"]["ci"] == [0.0, 0.0]
    assert rows["better"]["error_ratio"]["significant"] and rows["better"]["error_ratio"]["diff"] < 0
    with pytest.raises(ValueError, match="baseline"):
        pm.bootstrap_diffs(per, ["a"], "zzz", fn)
