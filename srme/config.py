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
class RegridCfg:
    # 1: data matrix on the acquisition grid (25 m); 2: interpolate shots and
    # receivers to dx/2 (12.5 m) before building the data matrix — alias-free surface
    # sum up to c / dx = 60 Hz. Predictions are output on the original traces only.
    factor: int = 1
    workers: int = 1                 # processes for the CMP interpolation
    par_window: float = 700.0        # m, near offsets: NMO + parabolic Radon windows
    lin_window: float = 500.0        # m, far offsets: linear Radon offset windows
    lin_twindow: float = 0.3         # s, far offsets: time windows
    p_max: float = 7.0e-4            # s/m, linear Radon slowness range
    split: list[float] = field(default_factory=lambda: [800.0, 1200.0])   # m, parabolic -> linear
    damping: float = 1e-3
    sparse_iters: int = 3
    fmax: float = 70.0
    holdout_every: int = 25          # QC on every n-th CMP (0 = off)
    write_su: bool = False           # also write the interpolated fine data as SU


@dataclass
class PreconditionCfg:
    direct: DirectCfg = field(default_factory=DirectCfg)
    nearoffset: NearOffsetCfg = field(default_factory=NearOffsetCfg)
    regrid: RegridCfg = field(default_factory=RegridCfg)
    datamatrix: DataMatrixCfg = field(default_factory=DataMatrixCfg)


@dataclass
class PredictCfg:
    # scalar: A = dx * scalar_value * 2ik * band — phase-correct, amplitude spectrum
    #         left to the adaptive subtraction (no wavelet/ghost deconvolution);
    # deterministic: A = -dx 2ikz / (S [2i sin(kz d)]^2) (see srme.predict.operator).
    operator: str = "deterministic"
    scalar_value: float = 1.0
    angles: str = "kx"               # kx: exact kz along the surface; vertical: kz = k
    dipole: bool = True              # 2D surface-integral factor 2 i kz
    wavelet: str = "ricker"          # ricker (scale from shotwat) | estimated (from shotwat)
    ricker_f0: float = 18.0
    source_scale: float | None = None   # overrides the shotwat calibration of the Ricker
    ghost_depth: float | None = None    # m; None = source depth from the headers
    water_velocity: float = 1500.0
    calib_band: list[float] = field(default_factory=lambda: [8.0, 50.0])
    calib_max_offset: float = 1000.0
    eps: float = 1e-3                # stabilisation, relative to max |S ghost^2|^2
    band: list[float] = field(default_factory=lambda: [2.0, 5.0, 55.0, 60.0])
    kx_pad: int = 2                  # zero padding of the inner axis for the kx operator
    # Spatial anti-alias mask on the surface sum: keep |kx| < min(k, 2 pi/dx - k)
    # (removes near-horizontal energy aliased above c / (2 dx) = 30 Hz).
    antialias: bool = False
    antialias_taper: float = 0.1     # roll-off width, fraction of the kx Nyquist
    # Output-offset blend [h1, h2] m: masked prediction for |offset| <= h1, unmasked
    # beyond h2 (far-offset multiples need the steep angles the mask removes).
    # None = mask at all offsets.
    antialias_offsets: list[float] | None = None
    # m, cosine taper of the surface integral at the line ends. Off by default: on
    # the analytic layer it removes genuine contributions and worsens the result
    # (see docs/DESIGN.md); kept as an option to test on the real data.
    edge_taper: float = 0.0
    iterations: int = 0              # 0 = one-pass SRME
    freq_block: int = 16
    save_matrix: bool = False        # also keep M_f [freq, grid, shot] (~P_f size)
    diag_tmin: float = 1.1           # s, start of the window for the fit against "mult"


@dataclass
class AdaptCfg:
    # l2: least squares; l1: hybrid L1/L2 by IRLS from the L2 filter (Guitton &
    # Verschuur 2004) — robust to strong localised residuals; see docs/DESIGN.md.
    method: str = "l2"
    # Data the prediction is matched to: "pre" = fs with the direct wave removed
    # (precondition, recorded channels); "fs" = raw input. The output is always
    # demult = fs - matched, so the direct wave stays (as in the reference gh).
    target: str = "pre"
    filter_len: float = 0.06         # s, total length (2L+1 samples, L = round(len/2/dt))
    win_t: float = 0.5               # s
    win_x: int = 32                  # traces (wider = less primary leakage)
    overlap_t: float = 0.5
    overlap_x: float = 0.5
    damping: float = 1e-3            # relative to mean diag of the window's normal matrix
    damping_floor: float = 1e-3      # relative to the gather-average of that diag
    l1_iters: int = 10               # IRLS iterations (method l1)
    l1_eps: float = 0.03             # hybrid threshold, relative to rms of the window data
    write_su: bool = True


@dataclass
class QCFocusCfg:
    name: str = "case"
    channels: list[int] = field(default_factory=lambda: [1])    # tracf numbers (1-based)
    tmin: float = 0.0
    tmax: float = 1.0
    plot_tmin: float | None = None
    plot_tmax: float | None = None


def _default_focus():
    return [QCFocusCfg("pegleg_ch1", [1], 3.20, 3.40, 2.5, 3.5),
            QCFocusCfg("primaries_ch1", [1], 2.60, 2.80, 2.5, 3.5)]


@dataclass
class QCCfg:
    # offset (m) -> time (s) of the mute above the first water-bottom multiple
    mute_curve: list[list[float]] = field(default_factory=lambda: [
        [150, 1.147], [500, 1.188], [1000, 1.316], [1500, 1.506],
        [1680, 1.586], [2000, 1.731], [2500, 1.959], [2975, 2.175]])
    mute_taper: float = 0.08
    mute_side: str = "after"          # after | before | centered (see srme.qc.mute)
    windows: list[list[float]] = field(default_factory=lambda: [
        [1.1, 1.8], [1.8, 2.5], [2.5, 3.504]])
    offset_bands: list[list[float]] = field(default_factory=lambda: [
        [0, 1000], [1000, 2000], [2000, 3000]])
    # Shots at each line end reported as "edge". None = from the geometry:
    # ceil(max_offset / (2 * shot_step)), the distance over which surface bounce
    # points of a shot can fall outside the shot range (60 shots for this line).
    edge_shots: int | None = None
    shots_to_plot: list[int] | None = None     # fldr values; None = automatic
    channels_to_plot: list[int] = field(default_factory=lambda: [1, 10, 60, 110])
    clip_percentile: float = 99.0
    focus: list[QCFocusCfg] = field(default_factory=_default_focus)
    figures: bool = True
    spectra_max_shots: int = 50
    dpi: int = 110


@dataclass
class Config:
    run: RunCfg = field(default_factory=RunCfg)
    data: DataCfg = field(default_factory=DataCfg)
    ingest: IngestCfg = field(default_factory=IngestCfg)
    precondition: PreconditionCfg = field(default_factory=PreconditionCfg)
    predict: PredictCfg = field(default_factory=PredictCfg)
    adapt: AdaptCfg = field(default_factory=AdaptCfg)
    qc: QCCfg = field(default_factory=QCCfg)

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
    if dataclasses.is_dataclass(t):
        return _build(t, v, where)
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
    if pc.regrid.factor not in (1, 2):
        raise ConfigError("precondition.regrid.factor must be 1 or 2")
    if len(pc.regrid.split) != 2 or pc.regrid.split[1] <= pc.regrid.split[0]:
        raise ConfigError("precondition.regrid.split must be [h1, h2] with h2 > h1")
    if pc.regrid.workers < 1:
        raise ConfigError("precondition.regrid.workers must be >= 1")
    if pc.datamatrix.pad_factor < 2:
        raise ConfigError("precondition.datamatrix.pad_factor must be >= 2")
    if not 0 <= pc.datamatrix.fmin < pc.datamatrix.fmax:
        raise ConfigError("precondition.datamatrix: need 0 <= fmin < fmax")
    pr = cfg.predict
    if pr.operator not in ("scalar", "deterministic"):
        raise ConfigError("predict.operator must be scalar|deterministic")
    if pr.angles not in ("kx", "vertical"):
        raise ConfigError("predict.angles must be kx|vertical")
    if pr.wavelet not in ("ricker", "estimated"):
        raise ConfigError("predict.wavelet must be ricker|estimated")
    if len(pr.band) != 4 or any(b < a for a, b in zip(pr.band, pr.band[1:])):
        raise ConfigError("predict.band must be 4 increasing frequencies")
    if len(pr.calib_band) != 2 or pr.calib_band[0] >= pr.calib_band[1]:
        raise ConfigError("predict.calib_band must be [fmin, fmax]")
    if pr.antialias_offsets is not None and (len(pr.antialias_offsets) != 2
                                             or pr.antialias_offsets[1] <= pr.antialias_offsets[0]):
        raise ConfigError("predict.antialias_offsets must be [h1, h2] with h2 > h1")
    if pr.iterations < 0:
        raise ConfigError("predict.iterations must be >= 0")
    if pr.iterations > 0 and pc.regrid.factor > 1:
        raise ConfigError("iterative SRME on the regridded (12.5 m) data matrix needs ~4 copies "
                          "of a ~2.8 GB matrix in RAM; not supported yet (use iterations: 0)")
    if pr.iterations > 0 and pr.operator == "scalar":
        raise ConfigError("iterative SRME needs predict.operator: deterministic "
                          "(the operator scale must be right)")
    ad = cfg.adapt
    if ad.method not in ("l2", "l1"):
        raise ConfigError("adapt.method must be l2|l1")
    if ad.l1_iters < 1 or ad.l1_eps <= 0:
        raise ConfigError("adapt: l1_iters >= 1 and l1_eps > 0 required")
    if ad.target not in ("pre", "fs"):
        raise ConfigError("adapt.target must be pre|fs")
    if ad.filter_len <= 0 or ad.win_t <= 0 or ad.win_x < 1:
        raise ConfigError("adapt: filter_len, win_t > 0 and win_x >= 1 required")
    if not (0 <= ad.overlap_t < 1 and 0 <= ad.overlap_x < 1):
        raise ConfigError("adapt: overlaps must be in [0, 1)")
    q = cfg.qc
    if q.mute_side not in ("after", "before", "centered"):
        raise ConfigError("qc.mute_side must be after|before|centered")
    mc = q.mute_curve
    if len(mc) < 2 or any(len(p) != 2 for p in mc) or any(b[0] <= a[0] for a, b in zip(mc, mc[1:])):
        raise ConfigError("qc.mute_curve: [[offset, time], ...] with offset increasing")
    for name, lst in (("windows", q.windows), ("offset_bands", q.offset_bands)):
        if any(len(p) != 2 or p[1] <= p[0] for p in lst):
            raise ConfigError(f"qc.{name}: [[min, max], ...] with max > min")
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
