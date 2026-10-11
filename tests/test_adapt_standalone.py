"""Adapt steps outside the SRME runner: units metadata on the parameters,
syntax-only regressor checks (sources resolved through ``ctx.aux``) and the
per-trace protection mask."""

import dataclasses
import typing

import numpy as np
import pytest

from srme import config as cfgmod
from srme.adapt import steps, zone
from srme.adapt.steps import Ctx, Wrappers, build_params, run_step
from srme.qc import mute
from srme.units import units_of

from test_adapt_bitwise import CURVE, OFF, gather

UNITS = {"s", "Hz", "m", "traces", "samples", "deg", "octave", None}


def _has_float(t) -> bool:
    return t is float or any(_has_float(a) for a in typing.get_args(t))


def _checked_classes():
    return [spec.Params for spec in steps.REGISTRY.values()] + \
        [cfgmod.ZoneCfg, cfgmod.BandCfg, cfgmod.ProtectCfg]


@pytest.mark.parametrize("cls", _checked_classes(), ids=lambda c: c.__qualname__)
def test_every_float_field_declares_units(cls):
    hints = typing.get_type_hints(cls)
    units = units_of(cls)
    missing = [f.name for f in dataclasses.fields(cls)
               if _has_float(hints[f.name]) and f.name not in units]
    assert not missing, f"{cls.__qualname__}: no units for {missing}"
    for name, u in units.items():
        assert all(x in UNITS for x in (u if isinstance(u, tuple) else (u,))), (name, u)


def test_time_fields_are_seconds():
    assert units_of(steps.get("l2_local").Params)["filter_len"] == "s"
    assert units_of(steps.get("l2_local").Params)["win_t"] == "s"
    assert units_of(steps.get("wavelet_unary_wiener").Params)["max_lag"] == "s"
    assert units_of(cfgmod.ZoneCfg)["taper_t"] == "s"
    assert units_of(cfgmod.ProtectCfg)["taper"] == "s"


# ------------------------------------------------------------------ regressors
@pytest.mark.parametrize("name", ["l2_local", "l2_global", "l1_match"])
def test_regressor_sources_are_free_names_at_step_level(name):
    p = build_params(name, {"regressors": ["model", "my_model:hilbert", "other@x"]})
    assert p.regressors == ["model", "my_model:hilbert", "other@x"]
    for bad, msg in ((":hilbert", "empty source"), ("model:sqrt", "transform")):
        with pytest.raises(ValueError, match=msg):
            build_params(name, {"regressors": [bad]})


def test_free_regressor_name_reads_ctx_aux():
    D, M, ctx = gather()
    ord2 = ctx.aux["predict@ord2"]
    p_cfg = build_params("l2_global", {"filter_len": 0.04, "regressors": ["model", "predict@ord2"]})
    p_free = build_params("l2_global", {"filter_len": 0.04, "regressors": ["model", "my_model"]})
    ref, _, _ = run_step("l2_global", D, M, ctx, p_cfg)
    out, _, _ = run_step("l2_global", D, M, Ctx(ctx.dt, ctx.t0, OFF, -OFF, 0 * OFF,
                                                  aux={"my_model": ord2}), p_free)
    assert np.array_equal(out, ref)


def test_config_still_rejects_unknown_stage_regressors():
    E = cfgmod.ConfigError
    with pytest.raises(E, match=r"adapt.chain\[0\] \(l2_global\): regressor 'my_model'"):
        cfgmod.from_dict({"adapt": {"chain": [{"step": "l2_global",
                                               "params": {"regressors": ["my_model"]}}]}})
    with pytest.raises(E, match="'previous' is now 'model'"):
        cfgmod.from_dict({"adapt": {"chain": [{"step": "l1_match",
                                               "params": {"regressors": ["previous:hilbert"]}}]}})
    cfgmod.from_dict({"adapt": {"chain": [{"params": {"regressors": ["pred", "predict@v:hilbert"]}}]}})


# ------------------------------------------------------------------ protection
def test_protect_mask_times_matches_the_curve_mask_bitwise():
    rng = np.random.default_rng(7)
    offsets = rng.uniform(-1500, 1500, 30)
    times = mute.mute_times(offsets, CURVE)
    for taper, t0 in ((0.05, 0.0), (0.0, 0.1)):
        ref = mute.weights(offsets, 300, 0.004, CURVE, taper, "after", t0)
        assert np.array_equal(zone.protect_mask(offsets, 300, 0.004, CURVE, taper, t0), ref)
        assert np.array_equal(zone.protect_mask_times(times, 300, 0.004, taper, t0), ref)


def test_protect_mask_times_per_trace():
    m = zone.protect_mask_times([0.2, 0.6], 200, 0.004, 0.08)
    t = 0.004 * np.arange(200)
    assert np.all(m[0, t <= 0.2] == 0) and np.all(m[0, t >= 0.28] == 1)
    assert np.all(m[1, t <= 0.6] == 0) and np.all(m[1, t >= 0.68] == 1)
    assert np.all(np.diff(m, axis=1) >= 0)


def test_protect_wrapper_accepts_times():
    D, M, ctx = gather()
    p = build_params("l2_global", {"filter_len": 0.04})
    by_curve, _, _ = run_step("l2_global", D, M, ctx, p,
                              Wrappers(protect={"curve": CURVE, "taper": 0.05}))
    by_times, _, _ = run_step("l2_global", D, M, ctx, p,
                              Wrappers(protect={"times": mute.mute_times(OFF, CURVE), "taper": 0.05}))
    assert np.array_equal(by_times, by_curve)
    # a time that does not follow any offset curve: protects only that trace's top
    times = np.full(len(OFF), -1.0)
    times[5] = 1.2
    out, _, _ = run_step("l2_global", D, M, ctx, p, Wrappers(protect={"times": times, "taper": 0.0}))
    free, _, _ = run_step("l2_global", D, M, ctx, p)
    assert np.all(out[5, :300] == 0) and np.array_equal(out[6], free[6])
    for bad in ({"taper": 0.05}, {"curve": CURVE, "times": times, "taper": 0.05},
                {"times": times[:-1], "taper": 0.05}):
        with pytest.raises(ValueError, match="protect"):
            run_step("l2_global", D, M, ctx, p, Wrappers(protect=bad))
