"""wiz modules for the adapt steps (the only SRME file that imports wiz).

Registered through the ``wiz.modules`` entry point (pyproject.toml): one module per
step of :data:`srme.adapt.steps.REGISTRY`, e.g. ::

    adapt_l2_local data=TRACE model=MODEL out=MATCHED primaries=PEST
        filter_len=40 win_t=400 regressors=MODEL,MODEL:hilbert,ORD2
        zone_tmin=600 protect=wb_twt-50 protect_taper=80 workers=4

Parameters are generated from the step's ``Params`` dataclass: fields with units
``s`` are given in ms (wiz's time unit) and converted back to s for the step;
Hz, m and traces are unchanged. Each gather runs through
:func:`srme.adapt.steps.run_step`, so the band / zone / protect wrappers and
``P_est = data - matched`` behave exactly as in the SRME adapt stage.
"""

from __future__ import annotations

import csv
import dataclasses
import inspect
import io
import logging
import os
import re
import types
import typing
import zipfile
from collections import deque

import numpy as np
from wiz import WizError
from wiz.dataset import _tmp_sibling, is_vector_name
from wiz.formatting import format_number
from wiz.runtime import Module, Param, register_module
from wiz.runtime.errors import ParamError

from . import config as cfgmod
from .adapt import steps as stepsmod
from .units import units_of

log = logging.getLogger("srme.wizmod")

NAMES = {"l2_global": "adapt_l2_global", "l2_local": "adapt_l2_local", "l1_match": "adapt_l1",
         "wavelet_unary_wiener": "adapt_wavelet", "curvelet_match": "adapt_curvelet_match",
         "curvelet_separation": "adapt_curvelet_sep"}
_SCALARS = {float: "float", int: "int", str: "str", bool: "bool"}
_LISTS = {float: "floats", int: "ints", str: "strs"}
_DIAG_STATS = ("rms_model", "rms_matched", "rms_change")


def module_name(step: str) -> str:
    return NAMES.get(step, f"adapt_{step}")


# ------------------------------------------------------------------ parameters
@dataclasses.dataclass(frozen=True)
class FieldMap:
    """One wiz parameter <-> one dataclass field."""
    param: str              # wiz parameter name
    field: str              # dataclass field name
    units: typing.Any       # the field's units (str, None or a tuple per list item)
    scalar: bool = False    # float | list[float]: one value given -> pass a scalar

    def factors(self, n: int) -> list[float]:
        """Multipliers ms -> s for the n values (1 where the units are not s)."""
        u = self.units if isinstance(self.units, tuple) else (self.units,) * n
        return [1e-3 if x == "s" else 1.0 for x in (u + (None,) * n)[:n]]

    def to_step(self, v):
        """wiz value (ms) -> dataclass value (s)."""
        if v is None:
            return None
        if isinstance(v, list):
            f = self.factors(len(v))
            out = [x / 1000 if k != 1.0 else x for x, k in zip(v, f)]
            return out[0] if self.scalar and len(out) == 1 else out
        return v / 1000 if self.units == "s" else v


def _comments(cls) -> dict[str, str]:
    """Field name -> its source comment (trailing, or the comment lines above it)."""
    try:
        src = inspect.getsource(cls)
    except (OSError, TypeError):
        return {}
    out, above = {}, []
    for line in src.splitlines()[1:]:
        s = line.strip()
        if s.startswith("#"):
            above.append(s.lstrip("# "))
            continue
        m = re.match(r"(\w+)\s*:[^#]*?(?:#\s*(.*))?$", s)
        if m:
            out[m.group(1)] = " ".join(above + ([m.group(2)] if m.group(2) else []))
        above = []
    return out


def _unit_text(u) -> str:
    if isinstance(u, tuple):
        return "[" + ", ".join(_unit_text(x) for x in u) + "]"
    return {"s": "ms", None: "-"}.get(u, u)


def _help(comment: str, u) -> str:
    # drop a leading unit word the comment repeats ("s, ...", "Hz, ...", "octaves, ...")
    comment = re.sub(r"^(s|Hz|m|traces|octaves|degrees)\b,?\s*", "", comment or "")
    if u is None or (isinstance(u, tuple) and not any(u)):
        return comment
    return f"{_unit_text(u)}" + (f"; {comment}" if comment else "")


def _wiz_type(hint) -> tuple[str, bool, bool]:
    """(wiz type, allow_none, scalar-or-list) of a dataclass field type."""
    alts, allow_none = [hint], False
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        alts = [a for a in typing.get_args(hint) if a is not type(None)]
        allow_none = len(alts) < len(typing.get_args(hint))
    if len(alts) == 1:
        t = alts[0]
        if t in _SCALARS:
            return _SCALARS[t], allow_none, False
        if typing.get_origin(t) is list and typing.get_args(t)[0] in _LISTS:
            return _LISTS[typing.get_args(t)[0]], allow_none, False
    if len(alts) == 2 and float in alts and list[float] in alts:
        return "floats", allow_none, True
    raise TypeError(f"unsupported field type {hint}")


def _default(f: dataclasses.Field):
    if f.default is not dataclasses.MISSING:
        return f.default
    if f.default_factory is not dataclasses.MISSING:
        return f.default_factory()
    return None


def generate_params(cls, prefix: str = "", skip=(), choices=None) -> tuple[list[Param], list[FieldMap]]:
    """wiz Params for the fields of dataclass ``cls`` (time fields in ms)."""
    hints = typing.get_type_hints(cls)
    units = units_of(cls)
    notes = _comments(cls)
    params, maps = [], []
    for f in dataclasses.fields(cls):
        if f.name in skip:
            continue
        wtype, allow_none, scalar = _wiz_type(hints[f.name])
        u = units.get(f.name)
        fm = FieldMap(prefix + f.name, f.name, u, scalar)
        d = _default(f)
        if isinstance(d, list):
            d = [_ms(x) if k != 1.0 else x for x, k in zip(d, fm.factors(len(d)))]
        elif d is not None and u == "s":
            d = _ms(d)
        params.append(Param(fm.param, wtype, default=d, allow_none=allow_none,
                            choices=(choices or {}).get(f.name),
                            help=_help(notes.get(f.name, ""), u)))
        maps.append(fm)
    return params, maps


def _ms(seconds: float) -> float:
    """s -> ms for display, rounded so that ms / 1000 gives back the same s."""
    return round(seconds * 1000, 9)


# ------------------------------------------------------------------ module
class AdaptModule(Module):
    """Base of the generated modules; subclasses set ``adapt_step``, ``params``, ``maps``."""
    trace_behavior = "1:1"
    requires_gathers = True
    adapt_step: typing.ClassVar[str] = ""
    maps: typing.ClassVar[tuple] = ()
    band_maps: typing.ClassVar[tuple] = ()
    zone_maps: typing.ClassVar[tuple] = ()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pending: deque = deque()
        self._pool = None
        self._stats = {k: [] for k in _DIAG_STATS}
        self._rows: list[dict] = []
        self._npz = None
        self._npz_names: set[str] = set()

    # -- validation ------------------------------------------------------------
    def _fail(self, param, msg):
        raise ParamError(self.name, param, f"parameter {param!r}: {msg}" if param else msg,
                         at_value=param is not None)

    def _new_vector(self, param: str, info) -> None:
        v = self.values[param]
        if v is None:
            return
        if not is_vector_name(v):
            self._fail(param, f"{v!r} is not a vector name (upper case: [A-Z][A-Z0-9_]*)")
        if v in info.vectors:
            self._fail(param, f"vector {v} already exists in the stream")

    def _params(self):
        """The step's Params (in s), checked by the step's own check()."""
        spec = stepsmod.get(self.adapt_step)
        kw = {fm.field: fm.to_step(self.values[fm.param]) for fm in self.maps}
        if "regressors" in self.values:
            kw["regressors"] = self._regressors()
        p = spec.Params(**kw)
        try:
            spec.check(p)
        except ValueError as e:
            msg = str(e)
            hits = [(m.start(), fm.param) for fm in self.maps
                    if (m := re.search(rf"\b{fm.field}\b", msg))]
            if "regressor" in msg and "regressors" in self.values:
                hits.append((msg.index("regressor"), "regressors"))
            self._fail(min(hits)[1] if hits else None, msg)
        return p

    def _regressors(self) -> list[str]:
        """regressors= vector refs -> step regressors: the model vector is 'model'."""
        refs = self.values["regressors"] or [self.values["model"]]
        out = []
        for r in refs:
            name, _, suffix = str(r).partition(":")
            src = "model" if name == self.values["model"] else name
            out.append(src + (f":{suffix}" if suffix else ""))
        return out

    def _aux_vectors(self) -> list[str]:
        if "regressors" not in self.values:
            return []
        names = [str(r).partition(":")[0] for r in self.values["regressors"] or []]
        return sorted(set(names) - {self.values["model"]})

    def _wrappers(self) -> stepsmod.Wrappers:
        v = self.values
        band = zone = protect = None
        if v["band_fmin"] is not None or v["band_fmax"] is not None:
            band = {fm.field: fm.to_step(v[fm.param]) for fm in self.band_maps}
            if band["fmin"] is not None and band["fmax"] is not None and band["fmax"] <= band["fmin"]:
                self._fail("band_fmax", "band_fmax must exceed band_fmin")
            if band["taper"] < 0:
                self._fail("band_taper", "must be >= 0")
        if any(v[f"zone_{k}"] is not None for k in ("tmin", "tmax", "hmin", "hmax")):
            zone = {fm.field: fm.to_step(v[fm.param]) for fm in self.zone_maps}
            for lo, hi in (("tmin", "tmax"), ("hmin", "hmax")):
                if zone[lo] is not None and zone[hi] is not None and zone[hi] <= zone[lo]:
                    self._fail(f"zone_{hi}", f"zone_{hi} must exceed zone_{lo}")
            for k in ("taper_t", "taper_h"):
                if zone[k] < 0:
                    self._fail(f"zone_{k}", "must be >= 0")
        if v["protect"] is not None:
            if v["protect_taper"] < 0:
                self._fail("protect_taper", "must be >= 0")
            protect = {"times": None, "taper": v["protect_taper"] / 1000}
        return stepsmod.Wrappers(band=band, zone=zone, protect=protect)

    def validate(self, info):
        v = self.values
        self._new_vector("out", info)
        self._new_vector("primaries", info)
        if v["primaries"] is not None and v["primaries"] == v["out"]:
            self._fail("primaries", "must differ from out")
        for r in v.get("regressors") or []:
            if r.suffix not in (None, "hilbert"):
                self._fail("regressors", f"{str(r)!r}: the only suffix is ':hilbert'")
        self.require_attributes(info, ["offset", "sx", "gx"])
        if info.t0 is None and not info.has("delrt"):
            self._fail(None, "the stream has no fixed t0 and no delrt attribute, so sample "
                             "times are unknown")
        if v["protect"] is not None and v["protect"].vectors:
            self._fail("protect", "a protection time is one value per trace: the expression "
                                  "cannot use vectors")
        if v["workers"] < 1:
            self._fail("workers", "must be >= 1")
        for k in ("diag", "diag_npz"):
            if v[k] is not None and not v[k].parent.is_dir():
                self._fail(k, f"directory {v[k].parent} does not exist")
        self.p = self._params()
        self.wrap = self._wrappers()
        self.info = info
        self.key_name = info.sort_keys[0].lstrip("-") if info.sort_keys else "key"
        out = info.replace()
        for k in ("out", "primaries"):
            if v[k] is not None:
                out.vectors[v[k]] = {"type": "f32"}
        return out

    # -- data ------------------------------------------------------------------
    def _ctx(self, g) -> stepsmod.Ctx:
        info = self.info
        if info.t0 is not None:
            t0 = info.t0 / 1000
        else:
            delrt = np.asarray(g.headers["delrt"])
            if np.any(delrt != delrt[0]):
                raise WizError(f"delrt varies within gather {g.key} "
                               f"({delrt.min():g} to {delrt.max():g} ms); the adapt steps need "
                               f"one start time per gather")
            t0 = float(delrt[0]) / 1000
        aux = {n: g.vectors[n] for n in self._aux_vectors()}
        return stepsmod.Ctx(info.dt / 1000, t0,
                            np.abs(np.asarray(g.headers["offset"], np.float64)),
                            np.asarray(g.headers["sx"], np.float64),
                            np.asarray(g.headers["gx"], np.float64), key=g.key, aux=aux)

    def _job(self, g) -> tuple:
        wrap = self.wrap
        if wrap.protect is not None:
            times = self.values["protect"].evaluate(g.headers, g.ntr) / 1000
            wrap = dataclasses.replace(wrap, protect=dict(wrap.protect, times=times))
        v = self.values
        return (self.adapt_step, g.vectors[v["data"]], g.vectors[v["model"]], self._ctx(g), self.p, wrap)

    def process(self, g):
        job = self._job(g)
        workers = self.values["workers"]
        if workers <= 1:
            yield self._emit(g, stepsmod.run_step(*job))
            return
        if self._pool is None:
            from concurrent.futures import ProcessPoolExecutor
            self._pool = ProcessPoolExecutor(max_workers=workers)
        self._pending.append((g, self._pool.submit(stepsmod.run_step, *job)))
        # bounded lookahead: block on the oldest gather once 4 x workers are in flight;
        # otherwise pass on whatever is already done at the front, in input order
        while self._pending and (len(self._pending) >= 4 * workers or self._pending[0][1].done()):
            g0, fut = self._pending.popleft()
            yield self._emit(g0, fut.result())

    def finish(self):
        while self._pending:
            g0, fut = self._pending.popleft()
            yield self._emit(g0, fut.result())
        self._shutdown()
        self._summary()

    def _emit(self, g, result):
        matched, p_est, diag = result
        v = self.values
        g.vectors[v["out"]] = matched
        if v["primaries"] is not None:
            g.vectors[v["primaries"]] = p_est
        self._diagnostics(g, diag)
        return g

    # -- diagnostics -------------------------------------------------------------
    def _key_text(self, key) -> str:
        return "_".join(format_number(k) for k in key) if key else "gather"

    def _diagnostics(self, g, diag: dict) -> None:
        for k in _DIAG_STATS:
            self._stats[k].append(diag[k])
        self.log.debug("%s: gather %s: %s", self.name, g.key,
                       "  ".join(f"{k}={diag[k]:.6g}" for k in _DIAG_STATS))
        if self.values["diag"] is not None:
            row = {self.key_name: self._key_text(g.key), "ntr": g.ntr}
            for k, x in diag.items():
                if np.ndim(x) == 0:
                    row[k] = x
            self._rows.append(row)
        if self.values["diag_npz"] is not None:
            if self._npz is None:
                self._npz_tmp = _tmp_sibling(self.values["diag_npz"])
                self._npz = zipfile.ZipFile(self._npz_tmp, "w", allowZip64=True)
            base = self._key_text(g.key)
            if base in self._npz_names:          # the same key value in two gathers
                n = 2
                while f"{base}~{n}" in self._npz_names:
                    n += 1
                base = f"{base}~{n}"
            self._npz_names.add(base)
            for k, x in diag.items():
                if np.ndim(x) > 0:
                    buf = io.BytesIO()
                    np.lib.format.write_array(buf, np.asanyarray(x), allow_pickle=False)
                    self._npz.writestr(f"{base}/{k}.npy", buf.getvalue())

    def _summary(self) -> None:
        if self._stats["rms_model"]:
            self.log.info("%s: %d gathers, median %s", self.name, len(self._stats["rms_model"]),
                          "  ".join(f"{k}={float(np.median(self._stats[k])):.6g}"
                                    for k in _DIAG_STATS))
        path = self.values["diag"]
        if path is not None:
            cols: list[str] = []
            for row in self._rows:
                cols += [k for k in row if k not in cols]
            tmp = _tmp_sibling(path)
            try:
                with tmp.open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(cols)
                    for row in self._rows:
                        w.writerow([_cell(row.get(c)) for c in cols])
                os.replace(tmp, path)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            self.log.info("%s: diagnostics of %d gathers written to %s", self.name,
                          len(self._rows), path)
        if self._npz is not None:
            self._npz.close()
            self._npz = None
            os.replace(self._npz_tmp, self.values["diag_npz"])
            self.log.info("%s: array diagnostics written to %s", self.name,
                          self.values["diag_npz"])

    def _shutdown(self, cancel: bool = False) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=not cancel, cancel_futures=cancel)
            self._pool = None

    def abort(self) -> None:
        self._pending.clear()
        self._shutdown(cancel=True)
        if self._npz is not None:
            self._npz.close()
            self._npz = None
            self._npz_tmp.unlink(missing_ok=True)


def _cell(x) -> str:
    if x is None:
        return ""
    if isinstance(x, (bool, np.bool_)):
        return str(int(x))
    if isinstance(x, (int, float, np.integer, np.floating)):
        return format_number(x)
    return str(x)


_COMMON = (
    Param("data", "vector", default="TRACE", help="the data the multiples are subtracted from"),
    Param("model", "vector", default="MODEL", help="the multiple model (e.g. the SRME prediction)"),
    Param("out", "str", required=True, help="new vector: the matched multiples"),
    Param("primaries", "str", help="new vector: data - matched (the estimated primaries)"),
)
_RUN = (
    Param("protect", "expr",
          help="ms per trace (e.g. wb_twt-50): nothing is subtracted above it; matched "
               "multiples ramp in below"),
    Param("protect_taper", "float", default=_ms(cfgmod.ProtectCfg().taper), help="ms, ramp below protect"),
    Param("workers", "int", default=1,
          help="processes over gathers (same results as 1); 4 x workers gathers in flight"),
    Param("diag", "path", help="CSV: one row per gather (key and every scalar diagnostic)"),
    Param("diag_npz", "path", help="npz of the array diagnostics, '<gather key>/<name>'"),
)


def make_module(step: str) -> type[AdaptModule]:
    """The wiz module class of one adapt step (not registered)."""
    spec = stepsmod.get(step)
    has_reg = any(f.name == "regressors" for f in dataclasses.fields(spec.Params))
    sparams, maps = generate_params(spec.Params, skip=("regressors",))
    bparams, bmaps = generate_params(cfgmod.BandCfg, "band_")
    zparams, zmaps = generate_params(cfgmod.ZoneCfg, "zone_",
                                     choices={"outside": ("model", "zero")})
    reg = (Param("regressors", "vectors", suffix=True,
                 help="VECTOR[:hilbert], jointly fitted (default: the model vector)"),) \
        if has_reg else ()
    params = _COMMON + reg + tuple(sparams) + tuple(bparams) + tuple(zparams) + _RUN
    names = [p.name for p in params]
    clash = sorted({n for n in names if names.count(n) > 1})
    if clash:
        raise TypeError(f"step {step}: parameter name(s) {clash} clash with the module's own")
    doc = (inspect.getdoc(spec.fn) or f"SRME adapt step {step}.").split("\n\n")[0]
    help_ = " ".join(doc.split()) + " (srme adapt step " + step + ")"
    cls = type(f"Adapt_{step}", (AdaptModule,),
               {"name": module_name(step), "help": help_, "adapt_step": step, "params": params,
                "maps": tuple(maps), "band_maps": tuple(bmaps), "zone_maps": tuple(zmaps),
                "__doc__": doc, "__module__": __name__})
    return cls


def register() -> list[str]:
    """Register one wiz module per adapt step; a step whose parameters cannot be
    expressed in wiz is skipped with a warning."""
    done = []
    for step in sorted(stepsmod.REGISTRY):
        try:
            cls = make_module(step)
        except TypeError as e:
            log.warning("srme: adapt step %s has no wiz module: %s", step, e)
            continue
        register_module(cls)
        done.append(cls.name)
    return done


MODULES = register()
