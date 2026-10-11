"""Adaptive steps: interchangeable tools chained by the ``adapt`` stage.

Contract
--------
A step is a pure function ``fn(D, M, ctx, p) -> (matched, diagnostics)``:

* ``D`` [ntr, nt]: the data the multiples are subtracted from (the adapt target);
* ``M`` [ntr, nt]: the current multiple model (the SRME prediction for the first
  step of a chain, the previous step's matched multiples afterwards);
* ``ctx`` (:class:`Ctx`): dt, t0, per-trace offsets / source x / receiver x, the
  gather domain and key, and ``aux`` — other models for this gather, sorted the
  same way (``aux["pred"]`` is the raw SRME prediction; other predictions by stage
  name, e.g. ``aux["predict@ord2"]``);
* ``p``: the step's typed parameter dataclass (physical units: s, Hz, traces).

It returns the matched multiples (same shape) and a dict of numpy arrays /
scalars for QC. Steps keep no state, do no I/O and are deterministic; the input
arrays are passed read-only. :func:`run_step` wraps every step with the shared
options (frequency band, zone, primary protection) and computes
``P_est = D - matched`` itself, so the identity holds for every step.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .. import band as bandmod
from .. import zone as zonemod


@dataclass(frozen=True)
class Ctx:
    dt: float
    t0: float
    offsets: np.ndarray            # [ntr] m (|offset|)
    src_x: np.ndarray              # [ntr] m
    rec_x: np.ndarray              # [ntr] m
    domain: str = "shot"
    key: tuple = ()
    aux: dict = field(default_factory=dict)


@dataclass
class StepSpec:
    name: str
    fn: Callable
    Params: type
    aux: Callable = lambda p: []   # stage names of extra predictions the step reads
    check: Callable = lambda p: None   # raise ValueError on invalid parameters


REGISTRY: dict[str, StepSpec] = {}


def register(name: str, Params: type, aux=None, check=None):
    def deco(fn):
        REGISTRY[name] = StepSpec(name, fn, Params, aux or (lambda p: []),
                                  check or (lambda p: None))
        return fn
    return deco


def get(name: str) -> StepSpec:
    if name not in REGISTRY:
        raise ValueError(f"unknown adapt step '{name}' (known: {', '.join(sorted(REGISTRY))})")
    return REGISTRY[name]


def build_params(name: str, raw: dict | None, where: str = "params"):
    """Typed, validated parameters of step ``name`` from a config mapping."""
    from ...config import _build
    spec = get(name)
    p = _build(spec.Params, raw or {}, where)
    spec.check(p)
    return p


def params_dict(p) -> dict:
    return dataclasses.asdict(p)


# ------------------------------------------------------------------ wrappers
@dataclass
class Wrappers:
    """Shared per-step options, resolved (curves in seconds / metres)."""
    band: dict | None = None       # {fmin, fmax, taper}
    zone: dict | None = None       # {tmin, tmax, hmin, hmax, taper_t, taper_h, outside}
    protect: dict | None = None    # {curve: [[h, t], ...], taper} or {times: [ntr] s, taper}


def _readonly(a):
    v = np.asarray(a).view()
    v.flags.writeable = False
    return v


def run_step(name: str, D, M, ctx: Ctx, p, wrap: Wrappers | None = None):
    """Run one step on one gather with the shared wrappers.
    Returns (matched float32, P_est float32, diagnostics)."""
    spec = get(name)
    wrap = wrap or Wrappers()
    D = _readonly(D)
    M = _readonly(M)
    nt = D.shape[-1]
    if wrap.band:
        b = wrap.band
        sp = lambda x: bandmod.split(x, ctx.dt, b["fmin"], b["fmax"], b["taper"])
        Db, _ = sp(D)
        Mb, Mout = sp(M)
        aux = {k: _readonly(sp(v)[0]) for k, v in ctx.aux.items()}
        cb = dataclasses.replace(ctx, aux=aux)
        out, diag = spec.fn(_readonly(Db), _readonly(Mb), cb, p)
        matched = (np.asarray(out, np.float64) + Mout).astype(np.float32)
    else:
        cr = dataclasses.replace(ctx, aux={k: _readonly(v) for k, v in ctx.aux.items()})
        out, diag = spec.fn(D, M, cr, p)
        matched = np.asarray(out, np.float32)
    if matched.shape != D.shape:
        raise ValueError(f"step '{name}' returned {matched.shape}, expected {D.shape}")
    if wrap.zone:
        z = wrap.zone
        Z = zonemod.weights(ctx.offsets, nt, ctx.dt, ctx.t0, z.get("tmin"), z.get("tmax"),
                            z.get("hmin"), z.get("hmax"), z["taper_t"], z["taper_h"])
        matched = zonemod.apply(matched, M, Z, z["outside"])
    if wrap.protect:
        pr = wrap.protect
        if ("curve" in pr) == ("times" in pr):
            raise ValueError("protect: give either 'curve' or 'times'")
        if "times" in pr:
            if np.shape(pr["times"]) != (D.shape[0],):
                raise ValueError(f"protect.times: {np.shape(pr['times'])}, expected ({D.shape[0]},)")
            mask = zonemod.protect_mask_times(pr["times"], nt, ctx.dt, pr["taper"], ctx.t0)
        else:
            mask = zonemod.protect_mask(ctx.offsets, nt, ctx.dt, pr["curve"], pr["taper"], ctx.t0)
        matched = (mask * matched).astype(np.float32)
    p_est = (D - matched).astype(np.float32)
    diag = dict(diag or {})
    change = np.asarray(matched, np.float64) - M
    diag.setdefault("rms_model", float(np.sqrt(np.mean(np.square(M, dtype=np.float64)))))
    diag.setdefault("rms_matched", float(np.sqrt(np.mean(np.square(matched, dtype=np.float64)))))
    diag.setdefault("rms_change", float(np.sqrt(np.mean(change * change))))
    return matched, p_est, diag


# populate the registry
from . import curvelet, l2, wavelet  # noqa: E402,F401


def _job(args):
    return run_step(*args)


def map_gathers(name: str, jobs, p, wrap: Wrappers | None = None, workers: int = 1):
    """``run_step`` over an iterable of ``(D, M, ctx)`` gathers, results in order.
    ``workers > 1``: a process pool, fed ``4 x workers`` gathers at a time (only those
    are held in memory). Steps are pure functions of their gather, so the results are
    the same as in the serial loop."""
    if workers <= 1:
        for D, M, ctx in jobs:
            yield run_step(name, D, M, ctx, p, wrap)
        return
    from concurrent.futures import ProcessPoolExecutor
    from itertools import islice
    it = iter(jobs)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        while chunk := list(islice(it, 4 * workers)):
            yield from ex.map(_job, [(name, D, M, ctx, p, wrap) for D, M, ctx in chunk])
