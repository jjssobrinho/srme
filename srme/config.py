"""Run configuration: one YAML file per run, parsed into typed dataclasses.

Unknown keys are errors (typos must not silently fall back to defaults).
Sections for later stages are added as those stages are implemented.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_DATA_DIR = "/home/jdasilva/workspace/processing/marm_multiple_model"


@dataclass
class RunCfg:
    name: str = "default"
    root: str = "srme_runs"          # run dir = <root>/<name>/<stage>/


@dataclass
class DataCfg:
    dir: str = DEFAULT_DATA_DIR
    # dataset name -> SU file (relative to ``dir`` unless absolute). "fs" is required.
    datasets: dict[str, str] = field(default_factory=lambda: {
        "fs": "marmousi_ii_shot_fs.su",
        "gh": "marmousi_ii_shot_gh.su",
        "mult": "marmousi_ii_shot_mult.su",
    })
    shotwat: str | None = "shotwat.rsf"
    # Optional shot subset (inclusive, on the fldr header). None = all shots.
    fldr_min: int | None = None
    fldr_max: int | None = None


@dataclass
class IngestCfg:
    # Relative tolerance (fraction of the grid step) for on-grid position checks.
    grid_tol: float = 1e-3
    # Expected cdp relation cdp = (sx + gx) / cdp_divisor; None skips the check.
    cdp_divisor: float | None = 25.0
    # Missing traces are zero-filled and flagged if allowed, else ingest fails.
    allow_missing: bool = True
    # Input hashing for provenance: "full" (sha256 of whole file) or "fast"
    # (size + mtime + sha256 of first and last MiB).
    hash_mode: str = "full"


@dataclass
class DirectCfg:
    # exact: subtract scale * shotwat (mirror-formulation model of the direct wave);
    # mute: top mute along t = |offset| / velocity + shift; none: leave as is.
    method: str = "exact"
    scale: float = 0.5e6
    mute_velocity: float = 1500.0
    mute_shift: float = 0.08         # s after the linear arrival (wavelet + ghost length)
    mute_taper: float = 0.04         # s, cosine ramp


@dataclass
class NearOffsetCfg:
    # parabolic_radon: NMO + high-resolution parabolic Radon, fitted on the
    # nearest measured offsets, predicted at the missing ones; none: zeros.
    method: str = "parabolic_radon"
    domain: str = "cmp"              # cmp (shot-domain fallback for low fold) | shot
    # NMO velocity function as [[t0_s, v_mps], ...] (piecewise linear, flat ends).
    # Default: water velocity, the slowest in the model, so every event is
    # over-corrected (q <= 0) and q_max only needs a small positive margin.
    velocity: list[list[float]] = field(default_factory=lambda: [[0.0, 1500.0]])
    fit_offset_max: float = 1000.0   # m, largest offset used in the fit (= h_ref)
    min_fold: int = 8                # CMP traces needed, else shot-domain fallback
    q_min: float = -0.40             # s, residual moveout at fit_offset_max
    q_max: float = 0.05
    nq: int | None = None            # None: from the alias criterion, 2x oversampled
    fmax: float = 70.0               # Hz, highest frequency fitted
    damping: float = 1e-3            # relative to mean diag of L W L^H
    sparse_iters: int = 3            # IRLS iterations (0 = plain damped LS)
    max_stretch: float = 1.0         # NMO stretch mute on fit traces
    upsample: int = 4                # time upsampling for NMO interpolation
    holdout_qc: bool = True          # refit without the nearest measured offsets
    holdout_every: int = 10          # ... on every n-th CMP, report error


@dataclass
class DataMatrixCfg:
    pad_factor: float = 2.0          # nfft >= pad_factor * ns (no wrap-around)
    fmin: float = 0.0
    fmax: float = 60.0
    freq_block: int = 32             # frequencies per write block (bounded memory)
    reciprocity: bool = True


@dataclass
class PreconditionCfg:
    direct: DirectCfg = field(default_factory=DirectCfg)
    nearoffset: NearOffsetCfg = field(default_factory=NearOffsetCfg)
    datamatrix: DataMatrixCfg = field(default_factory=DataMatrixCfg)


@dataclass
class Config:
    run: RunCfg = field(default_factory=RunCfg)
    data: DataCfg = field(default_factory=DataCfg)
    ingest: IngestCfg = field(default_factory=IngestCfg)
    precondition: PreconditionCfg = field(default_factory=PreconditionCfg)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class ConfigError(ValueError):
    pass


def _build(cls, raw, where: str):
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: expected a mapping")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - names
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}")
    kwargs = {}
    for k, v in raw.items():
        t = hints[k]
        if dataclasses.is_dataclass(t):
            kwargs[k] = _build(t, v, f"{where}.{k}")
        else:
            kwargs[k] = _coerce(t, v, f"{where}.{k}")
    return cls(**kwargs)


def _coerce(t, v, where):
    origin = typing.get_origin(t)
    args = typing.get_args(t)
    if origin in (typing.Union, types.UnionType):
        if v is None and type(None) in args:
            return None
        for a in args:
            if a is type(None):
                continue
            try:
                return _coerce(a, v, where)
            except ConfigError:
                pass
        raise ConfigError(f"{where}: {v!r} does not match {t}")
    if origin is dict:
        if not isinstance(v, dict):
            raise ConfigError(f"{where}: expected a mapping")
        return {str(k): _coerce(args[1], x, where) for k, x in v.items()}
    if origin is list:
        if not isinstance(v, list):
            raise ConfigError(f"{where}: expected a list")
        return [_coerce(args[0], x, where) for x in v]
    if t is float and isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if t is int and isinstance(v, int) and not isinstance(v, bool):
        return v
    if t is bool and isinstance(v, bool):
        return v
    if t is str and isinstance(v, str):
        return v
    raise ConfigError(f"{where}: {v!r} is not {getattr(t, '__name__', t)}")


def validate(cfg: Config) -> Config:
    if "fs" not in cfg.data.datasets:
        raise ConfigError("data.datasets must contain 'fs'")
    if cfg.ingest.hash_mode not in ("full", "fast"):
        raise ConfigError("ingest.hash_mode must be 'full' or 'fast'")
    pc = cfg.precondition
    if pc.direct.method not in ("exact", "mute", "none"):
        raise ConfigError("precondition.direct.method must be exact|mute|none")
    if pc.nearoffset.method not in ("parabolic_radon", "none"):
        raise ConfigError("precondition.nearoffset.method must be parabolic_radon|none")
    if pc.nearoffset.domain not in ("cmp", "shot"):
        raise ConfigError("precondition.nearoffset.domain must be cmp|shot")
    vel = pc.nearoffset.velocity
    if not vel or any(len(p) != 2 or p[1] <= 0 for p in vel) or \
            any(b[0] <= a[0] for a, b in zip(vel, vel[1:])):
        raise ConfigError("precondition.nearoffset.velocity: [[t, v], ...] with t increasing, v > 0")
    if pc.nearoffset.q_max <= pc.nearoffset.q_min:
        raise ConfigError("precondition.nearoffset: q_max must exceed q_min")
    if pc.datamatrix.pad_factor < 2:
        raise ConfigError("precondition.datamatrix.pad_factor must be >= 2")
    if not 0 <= pc.datamatrix.fmin < pc.datamatrix.fmax:
        raise ConfigError("precondition.datamatrix: need 0 <= fmin < fmax")
    if (cfg.data.fldr_min is not None and cfg.data.fldr_max is not None
            and cfg.data.fldr_min > cfg.data.fldr_max):
        raise ConfigError("data.fldr_min > data.fldr_max")
    return cfg


def from_dict(raw: dict | None) -> Config:
    return validate(_build(Config, raw or {}, "config"))


def load(path) -> Config:
    with open(path) as fh:
        return from_dict(yaml.safe_load(fh))


def dump(cfg: Config, path) -> None:
    Path(path).write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))


def resolve_data_path(cfg: Config, name: str) -> Path:
    p = Path(name)
    return p if p.is_absolute() else Path(cfg.data.dir) / p
