"""Bitwise regression of the adapt steps on a fixed synthetic gather.

The reference outputs in ``tests/fixtures/adapt_bitwise/`` were computed before the
steps were prepared for use outside the SRME runner (units metadata, syntax-only
regressor checks, per-trace protection); the matched multiples must stay identical
to the bit. Regenerate (only for an intended change of results) with

    python tests/test_adapt_bitwise.py --write

Bitwise equality assumes the same platform and numpy/scipy build as the fixtures.
"""

from pathlib import Path

import numpy as np
import pytest

from srme.adapt.steps import Ctx, Wrappers, build_params, run_step
from srme.wavelet import ricker

FIX = Path(__file__).parent / "fixtures" / "adapt_bitwise"
DT = 0.004
NT = 400
OFF = 25.0 * np.arange(48)
CURVE = [[0.0, 0.62], [600.0, 0.75], [1175.0, 1.0]]


def _events(evs, f0=20.0):
    t = DT * np.arange(NT)
    out = np.zeros((len(OFF), NT))
    for t0, v, a in evs:
        for i, ti in enumerate(np.sqrt(t0 ** 2 + (OFF / v) ** 2)):
            out[i] += a * ricker(t - ti, f0)
    return out


def gather():
    """(D, M, ctx): primaries + multiples, a model with gain, shift and noise errors,
    and a second prediction in ``aux``."""
    rng = np.random.default_rng(20261011)
    prim = _events([(0.5, 1800, 1.0), (0.9, 2400, 0.8)])
    mult = _events([(0.7, 1500, 1.0), (1.1, 1500, -0.7), (1.4, 1500, 0.5)])
    D = (prim + mult + 0.01 * rng.standard_normal(prim.shape)).astype(np.float32)
    M = (1.2 * np.roll(mult, 2, axis=1) + 0.02 * rng.standard_normal(prim.shape)).astype(np.float32)
    ord2 = (0.6 * _events([(1.4, 1500, 0.5)])).astype(np.float32)
    ctx = Ctx(DT, 0.0, OFF, -OFF, 0 * OFF, aux={"pred": M, "predict@ord2": ord2})
    return D, M, ctx


CASES = {
    "l2_local": ("l2_local", {"filter_len": 0.04, "win_t": 0.4, "win_x": 16,
                              "regressors": ["model", "model:hilbert", "pred"]}, {}),
    "l2_local_protect": ("l2_local", {"filter_len": 0.04, "win_t": 0.4, "win_x": 16},
                         {"protect": {"curve": CURVE, "taper": 0.05}}),
    "l2_global": ("l2_global", {"filter_len": 0.04, "regressors": ["model", "predict@ord2"]}, {}),
    "l1_match": ("l1_match", {"scope": "local", "filter_len": 0.04, "win_t": 0.4, "win_x": 16},
                 {"band": {"fmin": 8.0, "fmax": 45.0, "taper": 3.0}}),
    "wavelet_unary_wiener": ("wavelet_unary_wiener", {},
                             {"zone": {"tmin": 0.4, "tmax": 1.4, "hmin": None, "hmax": 900.0,
                                       "taper_t": 0.1, "taper_h": 200.0, "outside": "model"}}),
    "curvelet_match": ("curvelet_match", {}, {}),
    "curvelet_separation": ("curvelet_separation", {}, {}),
}


def compute(case: str) -> np.ndarray:
    name, params, wrap = CASES[case]
    D, M, ctx = gather()
    matched, _, _ = run_step(name, D, M, ctx, build_params(name, params), Wrappers(**wrap))
    return matched


@pytest.mark.parametrize("case", sorted(CASES))
def test_matched_is_bitwise_identical_to_reference(case):
    ref = np.load(FIX / f"{case}.npy")
    out = compute(case)
    assert out.dtype == ref.dtype and out.shape == ref.shape
    assert np.array_equal(out.view(np.uint32), ref.view(np.uint32))


if __name__ == "__main__":
    import sys
    if "--write" not in sys.argv:
        sys.exit("usage: python tests/test_adapt_bitwise.py --write")
    FIX.mkdir(parents=True, exist_ok=True)
    for c in sorted(CASES):
        np.save(FIX / f"{c}.npy", compute(c))
        print("wrote", FIX / f"{c}.npy")
