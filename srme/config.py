"""Run configuration: one YAML file per run, parsed into typed dataclasses.

Layout
------
* ``run``, ``data``: where the run and the input files are.
* ``dataset``: physical facts about the survey (water velocity, depths, wavelet,
  direct-wave model). Usually kept in a reusable *profile* file and pulled in
  with ``include: profiles/<name>.yaml`` (deep-merged; the run file wins).
* One section per processing step: ``ingest``, ``direct``, ``nearoffset``,
  ``regrid``, ``datamatrix``, ``operator``, ``predict``, ``adapt``, ``qc``.
  Each step reads the step(s) named in its ``input`` keys, which may be variants
  (``"predict@fine"``), so steps can be rerun and compared independently.

Rules: unknown keys are errors; ``None`` means "derive from the data/headers"
where the comment says so; nothing here is specific to one dataset — dataset
specifics live in profiles. ``srme init-config`` writes a commented template.

Command-line overrides: ``--set adapt.chain.0.params.win_x=64`` (YAML values).
"""

from __future__ import annotations

import copy
import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .units import unit

STEPS = ["ingest", "direct", "nearoffset", "regrid", "datamatrix", "operator", "predict",
         "adapt", "qc"]


# --------------------------------------------------------------------- run / data
@dataclass
class RunCfg:
    name: str = "default"
    root: str = "srme_runs"          # run dir = <root>/<name>/<step>[@variant]/


@dataclass
class DataCfg:
    dir: str = "."
    # dataset name -> SU file (relative to ``dir`` unless absolute). "fs" (the input
    # with free-surface multiples) is required; "gh" (multiple-free reference) and
    # "mult" (multiples reference) are optional and only used by QC/diagnostics.
    datasets: dict[str, str] = field(default_factory=lambda: {"fs": "fs.su"})
    fldr_min: int | None = None      # optional shot subset (inclusive, fldr header)
    fldr_max: int | None = None


# --------------------------------------------------------------------- dataset
@dataclass
class WaveletCfg:
    type: str = "ricker"             # ricker | estimated (from the direct-wave model)
    f0: float | None = None          # Hz, Ricker peak frequency (needed for type ricker)


@dataclass
class DirectModelCfg:
    file: str | None = None          # RSF/SU/NPY model of the direct wave [channel, time]
    scale: float = 1.0               # data units = scale * model
    scale_mode: str = "fixed"        # fixed | fit (least-squares factor from the data)


@dataclass
class DatasetCfg:
    # 2d: line sources (a true 2D experiment, e.g. 2D finite-difference modelling);
    # 3d: point sources recorded along a line (a real 2D seismic line) -> the 2D
    #     surface sum needs the 2.5D correction (predict.correction_25d)
    propagation: str = "2d"
    water_velocity: float = 1500.0   # m/s
    water_depth: float | None = None # m, flat-seafloor approximation (QC mute default)
    source_depth: float | None = None    # m; None = from headers (sdepth)
    receiver_depth: float | None = None  # m; None = from headers (-gelev)
    wavelet: WaveletCfg = field(default_factory=WaveletCfg)
    direct_model: DirectModelCfg = field(default_factory=DirectModelCfg)


# --------------------------------------------------------------------- steps
@dataclass
class IngestCfg:
    grid_tol: float = 1e-3           # fraction of the grid step for on-grid checks
    cdp_divisor: float | None = None # check cdp = (sx + gx) / divisor; None = report only
    allow_missing: bool = True       # missing traces zero-filled and flagged
    hash_mode: str = "full"          # full | fast (provenance hashing of inputs)


@dataclass
class DirectCfg:
    input: str = "ingest"
    # auto: model if dataset.direct_model.file is set, else mute;
    # model: subtract scale * model; mute: top mute along |h| / v + shift; none.
    method: str = "auto"
    mute_velocity: float | None = None   # m/s; None = dataset.water_velocity
    mute_shift: float = 0.08         # s after the linear arrival
    mute_taper: float = 0.04         # s
    fit_max_offset: float = 1000.0   # m, offsets used to fit/check the model scale


@dataclass
class NearOffsetCfg:
    input: str = "direct"
    method: str = "parabolic_radon"  # parabolic_radon | none
    domain: str = "cmp"              # cmp (shot fallback for low fold) | shot
    # NMO velocity [[t0, v], ...]; None = [[0, water_velocity]] (all events
    # over-corrected, q <= 0)
    velocity: list[list[float]] | None = None
    fit_offset_max: float = 1000.0   # m
    min_fold: int = 8
    q_min: float = -0.40             # s, residual moveout at fit_offset_max
    q_max: float = 0.05
    nq: int | None = None
    fmax: float = 70.0
    damping: float = 1e-3
    sparse_iters: int = 3
    max_stretch: float = 1.0
    upsample: int = 4
    holdout_qc: bool = True
    holdout_every: int = 10


@dataclass
class RegridCfg:
    input: str = "nearoffset"
    factor: int = 2                  # interpolate shots and receivers to dx / factor
    workers: int = 1
    par_window: float = 700.0        # m, near offsets: NMO + parabolic Radon windows
    lin_window: float = 500.0        # m, far offsets: linear Radon offset windows
    lin_twindow: float = 0.3         # s, far offsets: time windows
    p_max: float | None = None       # s/m; None = 1.05 / water_velocity
    split: list[float] = field(default_factory=lambda: [800.0, 1200.0])
    damping: float = 1e-3
    sparse_iters: int = 3
    fmax: float = 70.0
    holdout_every: int = 25
    write_su: bool = False


@dataclass
class DataMatrixCfg:
    input: str = "nearoffset"        # nearoffset | regrid (any variant)
    pad_factor: float = 2.0
    fmin: float = 0.0
    fmax: float = 60.0
    freq_block: int = 32
    reciprocity: bool = True
    # m: cosine taper of the data-matrix entries over the last `offset_taper` metres
    # before the maximum offset (both sides). The surface sum is then not cut abruptly
    # at the cable end, which otherwise leaves end-point (reverse-dip) artifacts in the
    # prediction at mid/far offsets. 0 = off.
    offset_taper: float = 0.0
    # Line extension (default off): virtual shots beyond the first/last shot, so the
    # surface sum has bounce points outside the shot range. Without it the sum stops
    # at the line ends: multiples of the edge shots are under-predicted and a
    # half-diffraction (the line-end term) appears. `replicate` copies the edge shot
    # gather laterally - valid only where the seafloor and shallow geology are about
    # flat near the line end; wrong where they change laterally.
    extend_left: float = 0.0         # m before the first shot (smallest x)
    extend_right: float = 0.0        # m after the last shot
    extend_method: str = "replicate"
    extend_taper: float = 0.0        # m, cosine taper over the outer end of each extension


@dataclass
class OperatorCfg:
    input: str = "datamatrix"
    direct: str = "direct"           # step holding the direct-wave model scale used
    type: str = "deterministic"      # deterministic | scalar
    scalar_value: float = 1.0
    angles: str = "kx"               # kx (exact) | vertical
    dipole: bool = True              # 2D surface-integral factor 2 i kz
    # ghosts at source and receiver: true for ghosted data; false for data deghosted
    # in processing (the operator then divides by the wavelet only)
    ghosts: bool = True
    source_scale: float | None = None    # overrides the calibration from the model
    calib_band: list[float] = field(default_factory=lambda: [8.0, 50.0])
    calib_max_offset: float = 1000.0
    eps: float = 1e-3
    band: list[float] = field(default_factory=lambda: [2.0, 5.0, 55.0, 60.0])
    kx_pad: int = 2
    antialias: bool = False          # mask |kx| < min(k, 2 pi/dx - k)
    antialias_taper: float = 0.1
    antialias_offsets: list[float] | None = None   # [h1, h2] blend by output offset
    # soft angular taper of the kx operator instead of the hard evanescent cut:
    # [theta1, theta2] degrees (1 below theta1, cosine to 0 at theta2); None = off
    grazing_taper: list[float] | None = None
    grazing_eps: float | None = None   # deghosting eps reached at theta2 (ramp from eps); None = eps


@dataclass
class McgTraceCfg:
    fldr: int = 1                    # shot (fldr header)
    channel: int = 1                 # channel (tracf, 1-based, offset order)


@dataclass
class ApertureCfg:
    # Midpoint-centred aperture of the surface sum (classic MCG aperture): positions
    # x_k with |x_k - (x_r + x_s)/2| < half_width contribute, cosine roll-off over the
    # last `taper` metres. None = full aperture (all positions where both legs exist).
    half_width: float | None = None  # m
    taper: float = 200.0             # m


@dataclass
class SeriesDampingCfg:
    length: float = 3000.0           # m, taper length from each line end
    value: float = 0.5               # weight of terms k >= 3 at the line end


@dataclass
class PredictCfg:
    input: str = "datamatrix"
    operator: str = "operator"
    # Optional data matrix for the LEFT factor: M = P_left A P. With P_left the data
    # matrix of a first pass's multiple-attenuated data (P0 estimate), this is a second
    # SRME pass (P - P0 = P0 A P exactly): higher orders are no longer over-predicted.
    left: str | None = None
    # 1: M = P A P (all orders, order k predicted k times); 2: the higher-order term
    # M2 = P A P A P, for use as a separate adapt regressor next to the order-1 prediction
    order: int = 1
    # N-term SRME series M = sum_{n<=N} (-1)^(n+1) P (A P)^n (THEORY 7): exact up to order N;
    # 1 = one pass (current behaviour). Streamed over frequency blocks: memory independent of N
    series_terms: int = 1
    # damp the output contributions of terms k >= 3 near the line ends (edge modes of AP):
    # {length: m from each line end, value: weight at the end}; None = off
    series_edge_damping: SeriesDampingCfg | None = None
    save_terms: bool = False         # also write each term's gathers (term1.npy ...) for QC
    iterations: int = 0              # 0 = one-pass SRME
    edge_taper: float = 0.0          # m
    freq_block: int = 16
    save_matrix: bool = False
    diag_tmin: float | None = None   # s, fit-to-reference window start; None = QC mute
    # Optional Multiple Contribution Gathers for selected output traces (QC output,
    # off by default): mcg.npy / mcg.su / mcg.json in the predict directory.
    mcg: list[McgTraceCfg] = field(default_factory=list)
    aperture: ApertureCfg = field(default_factory=ApertureCfg)
    # 2.5D correction (point-source data, 2D surface sum): (i w)^-1/2 and sqrt(2 pi sigma c)
    # with sigma = v t / 4. None = on when dataset.propagation is 3d.
    correction_25d: bool | None = None
    v25d: float | None = None        # m/s for sigma; None = water velocity


@dataclass
class ZoneCfg:
    """Where a chain step acts (None = unbounded); cosine ramps inside the edges."""
    tmin: float | None = unit("s", None)  # s
    tmax: float | None = unit("s", None)
    hmin: float | None = unit("m", None)  # m, |offset|
    hmax: float | None = unit("m", None)
    taper_t: float = unit("s", 0.1)  # s
    taper_h: float = unit("m", 200.0)  # m
    outside: str = "model"           # model: keep the incoming model outside | zero


@dataclass
class BandCfg:
    """Adapt only inside [fmin, fmax] (Hz); the rest of the model passes through."""
    fmin: float | None = unit("Hz", None)
    fmax: float | None = unit("Hz", None)
    taper: float = unit("Hz", 2.0)   # Hz, cosine ramps outside the band


@dataclass
class ProtectCfg:
    """No subtraction above a curve (offset m -> time s); None = first water-bottom
    multiple from dataset.water_depth minus ``lead``."""
    curve: list[list[float]] | None = unit(("m", "s"), None)
    lead: float = unit("s", 0.05)    # s
    taper: float = unit("s", 0.08)   # s, ramp below the curve


@dataclass
class ChainStepCfg:
    step: str = "l2_local"           # l2_global | l2_local | wavelet_unary_wiener | curvelet_separation
    name: str | None = None          # label (default: the step name)
    domain: str | None = None        # shot | common_offset | common_receiver; None = adapt.domain
    params: dict[str, typing.Any] = field(default_factory=dict)   # the step's parameters
    zone: ZoneCfg | None = None
    band: BandCfg | None = None
    protect: ProtectCfg | None = None


@dataclass
class AdaptInitCfg:
    """Start the chain from a saved step of another adapt stage instead of the prediction."""
    stage: str = "adapt"
    step: int = -1                   # step index in that stage's chain (-1 = last)


@dataclass
class AdaptCfg:
    input: str = "predict"
    target: str = "direct"           # step whose cube is matched (direct-removed data)
    domain: str = "shot"             # default gather domain of the chain steps
    chain: list[ChainStepCfg] = field(default_factory=lambda: [ChainStepCfg()])   # [] = no adaptive step
    init: AdaptInitCfg | None = None
    subtract_scale: float = 1.0      # demult = fs - subtract_scale * matched
    write_su: bool = True
    channels: list[int] | None = None   # tracf subset (quick tests): only these traces are
                                        # matched, the others keep the prediction unchanged
    workers: int = 1                 # processes over gathers (same results); also the QC gate


@dataclass
class QCFocusCfg:
    name: str = "case"
    channels: list[int] = field(default_factory=lambda: [1])    # tracf (1-based)
    tmin: float = 0.0
    tmax: float = 1.0
    plot_tmin: float | None = None
    plot_tmax: float | None = None


@dataclass
class QCGateCfg:
    """"Do no harm" gate: every chain step rerun with the TRUE multiples as model
    (needs the mult and gh references) on a few gathers of its domain."""
    enabled: bool = True
    ngathers: int = 6                # central gathers (shot / receiver) or spread (offset)
    max_residual_increase: float = 0.05
    min_e_ratio: float = 0.96
    gain_tolerance: float = 0.05     # |median |gain| - 1|
    max_phase_deg: float = 5.0       # |median phase|


@dataclass
class QCErrorsCfg:
    """Error-based QC (needs mult and gh): model error E = matched - mult, leakage
    corr(E, gh), amplitude ratio and LS gain per time x offset bin, for each run and its
    raw prediction; error panels with a common clip; paired comparison of runs."""
    enabled: bool = True
    time_bins: list[list[float]] | None = None    # s; None = bin_s steps from the mute to the end
    bin_s: float = 0.3
    offset_bins: list[list[float]] | None = None  # m; None = n_offset_bins equal bands
    n_offset_bins: int = 6
    channels: list[int] = field(default_factory=lambda: [1, 30, 110])   # error panels (tracf)
    pair: list[str] | None = None    # [a, b] runs for |E| difference panels; None = first two


@dataclass
class QCPairedCfg:
    """Paired per-shot comparison of every candidate with a baseline: differences of
    residual and E/gh with moving-block bootstrap confidence intervals over shots."""
    enabled: bool = True
    baseline: str | None = None      # None = the first candidate of qc.compare
    region: str = "centre"           # centre (falls back to all) | all | left_edge | right_edge
    n_boot: int = 2000
    block_shots: int = 20            # neighbouring shots share multiples: resample blocks
    seed: int = 0


@dataclass
class QCCfg:
    compare: list[str] = field(default_factory=lambda: ["adapt"])   # adapt variants
    per_step: bool = True            # also QC every step of each adapt chain
    gate: QCGateCfg = field(default_factory=QCGateCfg)
    paired: QCPairedCfg = field(default_factory=QCPairedCfg)
    errors: QCErrorsCfg = field(default_factory=QCErrorsCfg)
    # offset (m) -> time (s) mute above the first water-bottom multiple; None =
    # derived from dataset.water_depth (minus mute_lead), else no mute
    mute_curve: list[list[float]] | None = None
    mute_lead: float = 0.05          # s, derived curve starts this much earlier
    mute_taper: float = 0.08
    mute_side: str = "after"
    windows: list[list[float]] | None = None        # s; None = 3 equal after the mute
    offset_bands: list[list[float]] | None = None   # m; None = 3 equal bands
    edge_shots: int | None = None    # None = ceil(max_offset / (2 shot_step))
    shots_to_plot: list[int] | None = None
    channels_to_plot: list[int] | None = None       # None = 4 spread over the cable
    clip_percentile: float = 99.0
    focus: list[QCFocusCfg] = field(default_factory=list)
    figures: bool = True
    spectra_max_shots: int = 50
    dpi: int = 110
    channels: list[int] | None = None   # tracf subset: metrics, gate and errors on these only


@dataclass
class Config:
    run: RunCfg = field(default_factory=RunCfg)
    data: DataCfg = field(default_factory=DataCfg)
    dataset: DatasetCfg = field(default_factory=DatasetCfg)
    ingest: IngestCfg = field(default_factory=IngestCfg)
    direct: DirectCfg = field(default_factory=DirectCfg)
    nearoffset: NearOffsetCfg = field(default_factory=NearOffsetCfg)
    regrid: RegridCfg = field(default_factory=RegridCfg)
    datamatrix: DataMatrixCfg = field(default_factory=DataMatrixCfg)
    operator: OperatorCfg = field(default_factory=OperatorCfg)
    predict: PredictCfg = field(default_factory=PredictCfg)
    adapt: AdaptCfg = field(default_factory=AdaptCfg)
    qc: QCCfg = field(default_factory=QCCfg)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    # derived values (dataset-dependent defaults)
    def nmo_velocity(self) -> list[list[float]]:
        return self.nearoffset.velocity or [[0.0, self.dataset.water_velocity]]

    def mute_velocity(self) -> float:
        return self.direct.mute_velocity or self.dataset.water_velocity

    def use_25d(self) -> bool:
        c = self.predict.correction_25d
        return (self.dataset.propagation == "3d") if c is None else c


class ConfigError(ValueError):
    pass


# --------------------------------------------------------------------- parsing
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
    return cls(**{k: _coerce(hints[k], v, f"{where}.{k}") for k, v in raw.items()})


def _coerce(t, v, where):
    if t is typing.Any:
        return copy.deepcopy(v)
    if dataclasses.is_dataclass(t):
        return _build(t, v, where)
    origin = typing.get_origin(t)
    args = typing.get_args(t)
    if origin in (typing.Union, types.UnionType):
        if v is None and type(None) in args:
            return None
        errors = []
        for a in args:
            if a is type(None):
                continue
            try:
                return _coerce(a, v, where)
            except ConfigError as e:
                errors.append(str(e))
        raise ConfigError(errors[0] if len(errors) == 1 else f"{where}: {v!r} does not match {t}")
    if origin is dict:
        if not isinstance(v, dict):
            raise ConfigError(f"{where}: expected a mapping")
        return {str(k): _coerce(args[1], x, where) for k, x in v.items()}
    if origin is list:
        if not isinstance(v, list):
            raise ConfigError(f"{where}: expected a list")
        return [_coerce(args[0], x, f"{where}[{i}]") for i, x in enumerate(v)]
    if t is float and isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if t is int and isinstance(v, int) and not isinstance(v, bool):
        return v
    if t is bool and isinstance(v, bool):
        return v
    if t is str and isinstance(v, str):
        return v
    raise ConfigError(f"{where}: {v!r} is not {getattr(t, '__name__', t)}")


def _check_stage_ref(name: str, where: str) -> None:
    step = name.split("@", 1)[0]
    if step not in STEPS:
        raise ConfigError(f"{where}: '{name}' is not a step name (optionally @variant)")


def _validate_chain(cfg: Config) -> None:
    from .adapt import sorting
    from .adapt import steps as stepsmod
    E = ConfigError
    ad = cfg.adapt
    # an empty chain is allowed: the matched multiples are the prediction itself
    # (the recommended setting with the N-term series prediction, DESIGN.md)
    try:
        sorting.canonical(ad.domain)
    except ValueError as e:
        raise E(f"adapt.domain: {e}") from None
    for i, c in enumerate(ad.chain):
        w = f"adapt.chain[{i}]"
        try:
            stepsmod.get(c.step)
            sorting.canonical(c.domain or ad.domain)
            p = stepsmod.build_params(c.step, c.params, f"{w}.params")
        except ConfigError:
            raise
        except ValueError as e:
            raise E(f"{w} ({c.step}): {e}") from None
        # regressor sources are stage names here (the steps only check the syntax)
        for r in getattr(p, "regressors", None) or []:
            src = r.partition(":")[0]
            if src == "previous":
                raise E(f"{w} ({c.step}): regressor 'previous' is now 'model' (the incoming model)")
            if src not in ("model", "pred") and step_name_of(src) not in STEPS:
                raise E(f"{w} ({c.step}): regressor '{r}': '{src}' is not a step name "
                        f"(optionally @variant)")
        if c.name is not None and (not c.name or "/" in c.name):
            raise E(f"{w}.name must be non-empty without '/'")
        z = c.zone
        if z is not None:
            for lo, hi, nm in ((z.tmin, z.tmax, "t"), (z.hmin, z.hmax, "h")):
                if lo is not None and hi is not None and hi <= lo:
                    raise E(f"{w}.zone: {nm}max must exceed {nm}min")
            if z.taper_t < 0 or z.taper_h < 0:
                raise E(f"{w}.zone: tapers must be >= 0")
            if z.outside not in ("model", "zero"):
                raise E(f"{w}.zone.outside must be model|zero")
        b = c.band
        if b is not None:
            if b.fmin is None and b.fmax is None:
                raise E(f"{w}.band: give fmin and/or fmax")
            if b.fmin is not None and b.fmax is not None and b.fmax <= b.fmin:
                raise E(f"{w}.band: fmax must exceed fmin")
            if b.taper < 0:
                raise E(f"{w}.band.taper must be >= 0")
        pr = c.protect
        if pr is not None:
            if pr.curve is None and cfg.dataset.water_depth is None:
                raise E(f"{w}.protect: no curve and no dataset.water_depth")
            mc = pr.curve
            if mc is not None and (len(mc) < 2 or any(len(q) != 2 for q in mc)
                                   or any(b2[0] <= a2[0] for a2, b2 in zip(mc, mc[1:]))):
                raise E(f"{w}.protect.curve: [[offset, time], ...] with offset increasing")
    if ad.init is not None and step_name_of(ad.init.stage) != "adapt":
        raise E("adapt.init.stage must be an adapt stage")


def step_name_of(stage: str) -> str:
    return stage.split("@", 1)[0]


def validate(cfg: Config) -> Config:
    E = ConfigError
    if "fs" not in cfg.data.datasets:
        raise E("data.datasets must contain 'fs'")
    if (cfg.data.fldr_min is not None and cfg.data.fldr_max is not None
            and cfg.data.fldr_min > cfg.data.fldr_max):
        raise E("data.fldr_min > data.fldr_max")
    ds = cfg.dataset
    if ds.water_velocity <= 0:
        raise E("dataset.water_velocity must be > 0")
    if ds.propagation not in ("2d", "3d"):
        raise E("dataset.propagation must be 2d|3d")
    if ds.wavelet.type not in ("ricker", "estimated"):
        raise E("dataset.wavelet.type must be ricker|estimated")
    if ds.direct_model.scale_mode not in ("fixed", "fit"):
        raise E("dataset.direct_model.scale_mode must be fixed|fit")
    if cfg.ingest.hash_mode not in ("full", "fast"):
        raise E("ingest.hash_mode must be full|fast")
    if cfg.direct.method not in ("auto", "model", "mute", "none"):
        raise E("direct.method must be auto|model|mute|none")
    if cfg.direct.method == "model" and not ds.direct_model.file:
        raise E("direct.method: model needs dataset.direct_model.file")
    no = cfg.nearoffset
    if no.method not in ("parabolic_radon", "none"):
        raise E("nearoffset.method must be parabolic_radon|none")
    if no.domain not in ("cmp", "shot"):
        raise E("nearoffset.domain must be cmp|shot")
    vel = cfg.nmo_velocity()
    if any(len(p) != 2 or p[1] <= 0 for p in vel) or \
            any(b[0] <= a[0] for a, b in zip(vel, vel[1:])):
        raise E("nearoffset.velocity: [[t, v], ...] with t increasing, v > 0")
    if no.q_max <= no.q_min:
        raise E("nearoffset: q_max must exceed q_min")
    rg = cfg.regrid
    if rg.factor != 2:
        raise E("regrid.factor: only 2 is implemented")
    if len(rg.split) != 2 or rg.split[1] <= rg.split[0]:
        raise E("regrid.split must be [h1, h2] with h2 > h1")
    if rg.workers < 1:
        raise E("regrid.workers must be >= 1")
    dm = cfg.datamatrix
    if dm.offset_taper < 0:
        raise E("datamatrix.offset_taper must be >= 0")
    if dm.extend_left < 0 or dm.extend_right < 0 or dm.extend_taper < 0:
        raise E("datamatrix.extend_left/extend_right/extend_taper must be >= 0")
    if dm.extend_method not in ("replicate",):
        raise E("datamatrix.extend_method must be replicate")
    if dm.extend_taper > 0 and dm.extend_taper > max(dm.extend_left, dm.extend_right):
        raise E("datamatrix.extend_taper must not exceed the extension length")
    if dm.pad_factor < 2:
        raise E("datamatrix.pad_factor must be >= 2")
    if not 0 <= dm.fmin < dm.fmax:
        raise E("datamatrix: need 0 <= fmin < fmax")
    if dm.input.split("@")[0] not in ("nearoffset", "regrid"):
        raise E("datamatrix.input must be nearoffset or regrid (optionally @variant)")
    op = cfg.operator
    if op.type not in ("scalar", "deterministic"):
        raise E("operator.type must be scalar|deterministic")
    if op.angles not in ("kx", "vertical"):
        raise E("operator.angles must be kx|vertical")
    if len(op.band) != 4 or any(b < a for a, b in zip(op.band, op.band[1:])):
        raise E("operator.band must be 4 increasing frequencies")
    if len(op.calib_band) != 2 or op.calib_band[0] >= op.calib_band[1]:
        raise E("operator.calib_band must be [fmin, fmax]")
    if op.antialias_offsets is not None and (len(op.antialias_offsets) != 2
                                             or op.antialias_offsets[1] <= op.antialias_offsets[0]):
        raise E("operator.antialias_offsets must be [h1, h2] with h2 > h1")
    pr = cfg.predict
    if pr.iterations < 0:
        raise E("predict.iterations must be >= 0")
    ap = pr.aperture
    if ap.half_width is not None:
        if not (ap.half_width > ap.taper > 0):
            raise E("predict.aperture: need half_width > taper > 0")
        if pr.iterations > 0:
            raise E("predict.aperture is available for one-pass prediction only")
        if pr.save_matrix:
            raise E("predict.aperture computes the output traces only: save_matrix unavailable")
    if cfg.use_25d() and (pr.iterations > 0 or pr.order == 2):
        raise E("predict.correction_25d (one surface bounce) is not available with iterations "
                "or order 2")
    if pr.order not in (1, 2):
        raise E("predict.order must be 1 or 2")
    if pr.series_terms < 1:
        raise E("predict.series_terms must be >= 1")
    if pr.series_terms > 1 and (pr.order != 1 or pr.iterations > 0 or pr.left is not None
                                or pr.aperture.half_width is not None or pr.save_matrix):
        raise E("predict.series_terms > 1 is a plain product series: not with order 2, "
                "iterations, left, aperture or save_matrix")
    if cfg.use_25d() and pr.series_terms > 1:
        raise E("predict.correction_25d (one surface bounce) is not available with series_terms > 1")
    sd = pr.series_edge_damping
    if sd is not None and (pr.series_terms < 3 or sd.length <= 0 or not 0 <= sd.value <= 1):
        raise E("predict.series_edge_damping needs series_terms >= 3, length > 0 and 0 <= value <= 1")
    if pr.save_terms and pr.series_terms < 2 and pr.order != 2:
        raise E("predict.save_terms needs series_terms >= 2 or order 2")
    if pr.order == 2 and (pr.iterations > 0 or pr.left is not None or pr.mcg or pr.save_matrix
                          or pr.aperture.half_width is not None):
        raise E("predict.order 2 is a plain one-pass product: not with iterations, left, "
                "mcg or aperture")
    if pr.left is not None:
        _check_stage_ref(pr.left, "predict.left")
        if pr.iterations > 0:
            raise E("predict.left (second pass) and iterations are exclusive")
    if pr.mcg and pr.iterations > 0:
        raise E("predict.mcg is available for one-pass prediction only (iterations: 0)")
    if any(t.channel < 1 for t in pr.mcg):
        raise E("predict.mcg: channel is 1-based")
    if pr.iterations > 0 and op.type == "scalar":
        raise E("iterative SRME needs operator.type: deterministic")
    if pr.iterations > 0 and dm.input.split("@")[0] == "regrid":
        raise E("iterative SRME on a regridded data matrix needs ~4 copies of a multi-GB "
                "matrix in RAM; not supported yet (use iterations: 0)")
    gt = cfg.operator.grazing_taper
    if gt is not None and (len(gt) != 2 or not 0 < gt[0] < gt[1] <= 90):
        raise E("operator.grazing_taper must be [theta1, theta2] with 0 < theta1 < theta2 <= 90")
    if gt is not None and cfg.operator.angles != "kx":
        raise E("operator.grazing_taper needs operator.angles: kx")
    if cfg.operator.grazing_eps is not None and (gt is None or cfg.operator.grazing_eps <= 0):
        raise E("operator.grazing_eps needs operator.grazing_taper and must be > 0")
    ad = cfg.adapt
    _validate_chain(cfg)
    if ad.subtract_scale < 0:
        raise E("adapt.subtract_scale must be >= 0")
    if ad.workers < 1:
        raise E("adapt.workers must be >= 1")
    q = cfg.qc
    for name, ch in (("adapt.channels", ad.channels), ("qc.channels", q.channels)):
        if ch is not None and (not ch or any(int(c) != c or c < 1 for c in ch)):
            raise E(f"{name} must be a non-empty list of channel numbers (tracf, >= 1)")
    if q.errors.bin_s <= 0 or q.errors.n_offset_bins < 1:
        raise E("qc.errors: bin_s > 0 and n_offset_bins >= 1 required")
    if q.errors.pair is not None and len(q.errors.pair) != 2:
        raise E("qc.errors.pair must name two compared runs")
    if q.paired.n_boot < 100 or q.paired.block_shots < 1:
        raise E("qc.paired: n_boot >= 100 and block_shots >= 1 required")
    if q.paired.region not in ("centre", "all", "left_edge", "right_edge"):
        raise E("qc.paired.region must be centre|all|left_edge|right_edge")
    if q.gate.ngathers < 1 or q.gate.min_e_ratio <= 0 or q.gate.gain_tolerance < 0:
        raise E("qc.gate: ngathers >= 1, min_e_ratio > 0 and gain_tolerance >= 0 required")
    if q.mute_side not in ("after", "before", "centered"):
        raise E("qc.mute_side must be after|before|centered")
    mc = q.mute_curve
    if mc is not None and (len(mc) < 2 or any(len(p) != 2 for p in mc)
                           or any(b[0] <= a[0] for a, b in zip(mc, mc[1:]))):
        raise E("qc.mute_curve: [[offset, time], ...] with offset increasing")
    for name, lst in (("windows", q.windows), ("offset_bands", q.offset_bands)):
        if lst is not None and any(len(p) != 2 or p[1] <= p[0] for p in lst):
            raise E(f"qc.{name}: [[min, max], ...] with max > min")
    for where, ref in [("direct.input", cfg.direct.input), ("nearoffset.input", no.input),
                       ("regrid.input", rg.input), ("datamatrix.input", dm.input),
                       ("operator.input", op.input), ("operator.direct", op.direct),
                       ("predict.input", pr.input), ("predict.operator", pr.operator),
                       ("adapt.input", ad.input), ("adapt.target", ad.target)] + \
            ([("adapt.init.stage", ad.init.stage)] if ad.init else []) + \
            [("qc.compare", c) for c in q.compare]:
        _check_stage_ref(ref, where)
    return cfg


# --------------------------------------------------------------------- loading
def deep_merge(base: dict, over: dict) -> dict:
    """Recursive dict merge; ``over`` wins, lists are replaced."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def read_yaml(path) -> dict:
    """YAML with optional ``include: <file or list>`` (relative to this file)."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    inc = raw.pop("include", None)
    if inc is None:
        return raw
    base: dict = {}
    for f in [inc] if isinstance(inc, str) else inc:
        p = Path(f)
        base = deep_merge(base, read_yaml(p if p.is_absolute() else path.parent / p))
    return deep_merge(base, raw)


def apply_overrides(raw: dict, overrides: list[str] | None) -> dict:
    """``a.b.c=value`` (value parsed as YAML); integer components index lists."""
    raw = copy.deepcopy(raw)
    for ov in overrides or []:
        key, sep, val = ov.partition("=")
        if not sep:
            raise ConfigError(f"--set expects key=value, got '{ov}'")
        parts = key.strip().split(".")
        node = raw
        for i, part in enumerate(parts):
            last = i == len(parts) - 1
            if isinstance(node, list):
                idx = int(part)
                while len(node) <= idx:
                    node.append({})
                if last:
                    node[idx] = yaml.safe_load(val)
                else:
                    node = node[idx]
            else:
                if last:
                    node[part] = yaml.safe_load(val)
                else:
                    if node.get(part) is None:
                        node[part] = [] if parts[i + 1].isdigit() else {}
                    node = node[part]
    return raw


def from_dict(raw: dict | None) -> Config:
    if isinstance((raw or {}).get("adapt"), dict) and "passes" in raw["adapt"]:
        raise ConfigError("adapt.passes was replaced by adapt.chain: each pass becomes "
                          "{step: l2_local, domain: ..., params: {...}, zone: {...}} "
                          "(see docs/WORKFLOW.md)")
    return validate(_build(Config, raw or {}, "config"))


def load(path, overrides: list[str] | None = None) -> Config:
    return from_dict(apply_overrides(read_yaml(path), overrides))


def dump(cfg: Config, path) -> None:
    Path(path).write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))


def resolve_data_path(cfg: Config, name: str) -> Path:
    p = Path(name)
    return p if p.is_absolute() else Path(cfg.data.dir) / p
