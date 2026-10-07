# Workflow and parameters

The flow is a chain of independent **steps**. Each step:
- has a section in the run YAML;
- reads only the steps named in its `input` keys;
- writes `srme_runs/<run>/<step>[@variant]/` with its arrays, a QC JSON,
  `provenance.json`, `config.resolved.yaml` and `stage.log`.

Any step can be rerun alone, under a variant name, with command-line overrides,
and compared with the other variants in QC.

```
ingest ─► direct ─► nearoffset ─┬────────────► datamatrix ─► operator ─┐
                                └─► regrid ─┘        └──────────────────┴─► predict ─► adapt ─► qc
```

Nothing is specific to one dataset:
- the physical facts live in the `dataset` section, usually in a **profile**
  (`profiles/<name>.yaml`, pulled in with `include:`);
- values left `null` are derived from the headers or the data;
- `srme init-config --fs <file.su> [--gh ..] [--mult ..] [--direct-model ..] --name <run> --out run.yaml`
  writes a fully commented YAML with every parameter, its suggested default, and the
  survey summary from the headers.

## Dataset (profile)

| key | default | meaning |
|---|---|---|
| `propagation` | 2d | `2d`: line sources (true 2D experiment, e.g. 2D FD modelling); `3d`: point sources along a line (a real 2D seismic line) → the 2.5D correction is applied in `predict` and the source calibration uses the 3D direct field |
| `water_velocity` | 1500 | m/s; default NMO and mute velocity, operator, regrid slope limit |
| `water_depth` | null | m; QC mute = first water-bottom multiple if no explicit curve |
| `source_depth`, `receiver_depth` | null → headers | ghosts in the operator and the direct-wave calibration (may differ) |
| `wavelet.type` | ricker | `ricker` or `estimated` (per-frequency, from the direct-wave model) |
| `wavelet.f0` | null | Ricker peak; null → peak of the estimated signature |
| `direct_model.file` | null | RSF/SU/NPY model [channel, time]; none → direct step mutes |
| `direct_model.scale` | 1.0 | data = scale × model |
| `direct_model.scale_mode` | fixed | `fit`: multiply by the least-squares factor measured on the data |

## Preconditioning

**`direct`** — direct-wave removal. Input `ingest`. Output `data.npy`, `direct_qc.json`.

| key | default | |
|---|---|---|
| `method` | auto | `model` if a model is configured, else `mute`; or `none` |
| `mute_velocity` | null → water velocity | mute line \|h\|/v + shift |
| `mute_shift` / `mute_taper` | 0.08 / 0.04 s | |
| `fit_max_offset` | 1000 m | offsets used to fit/check the model scale |

**`nearoffset`** — reconstruction of 0 … min offset (NMO + sparse parabolic Radon in
CMPs; shot-domain fallback where the CMP fold is low). Input `direct`. Output: a
gather set (full offset axis) and `nearoffset_qc.json` (fit misfit, hold-out error).

| key | default | |
|---|---|---|
| `method` | parabolic_radon | or `none` |
| `domain` | cmp | `cmp` or `shot` |
| `velocity` | null → [[0, water v]] | NMO law; water velocity puts every event at q ≤ 0 |
| `fit_offset_max` | 1000 m | measured offsets used |
| `q_min`, `q_max` | −0.40, 0.05 s | residual moveout at `fit_offset_max` |
| `damping`, `sparse_iters` | 1e-3, 3 | |
| `min_fold` | 8 | CMP traces needed, else the shot domain |
| `holdout_qc`, `holdout_every` | true, 10 | real-data error estimate |

**`regrid`** (optional) — shots and receivers to dx/2. Input `nearoffset`. Output: a
gather set at dx/2 (measured traces untouched), `regrid_qc.json`, optional
`gathers.su`.

| key | default | |
|---|---|---|
| `workers` | 1 | parallel processes |
| `split` | [800, 1200] m | below: NMO + parabolic Radon; above: linear Radon without NMO |
| `par_window` | 700 m | parabolic offset windows |
| `lin_window` / `lin_twindow` | 500 m / 0.3 s | linear Radon windows |
| `p_max` | null → 1.05 / water v | slope range of the linear Radon |
| `damping`, `sparse_iters`, `fmax` | 1e-3, 3, 70 Hz | |
| `holdout_every` | 25 | upper-bound error estimate (twice the real gaps) |

**`datamatrix`** — reciprocity + P(x_r, x_s, f). Input `nearoffset` or `regrid`.
Output `P_f.npy`, flags, `datamatrix.json`.

| key | default | |
|---|---|---|
| `reciprocity` | true | fill receivers ahead of the source from the shot at that position |
| `pad_factor` | 2 | time zero-padding (no wrap-around) |
| `fmin`, `fmax` | 0, 60 Hz | |
| `offset_taper` | 0 m | cosine taper of P over the last metres before the maximum offset (both sides); softens the cable-end truncation of the surface sum (DESIGN, stage 3) |
| `extend_left`, `extend_right` | 0 m | line extension: virtual shots beyond the first / last shot, so the surface sum has bounce points outside the shot range. Only where the seafloor and shallow geology are about flat near the line end |
| `extend_method` | replicate | virtual shots are lateral copies of the edge shot gather |
| `extend_taper` | 0 m | cosine taper over the outer end of the extension |

## Prediction

**`operator`** — A(f, k_x) = −Δx·2ik_z / (S·[2i sin(k_z d_s)]·[2i sin(k_z d_r)])
(`docs/THEORY.md`). Inputs `datamatrix`, the ingest, and `direct` (for the fitted
scale). Output `A.npy` (`A_far.npy` with the anti-alias blend), `operator.json`.

| key | default | |
|---|---|---|
| `type` | deterministic | `scalar`: phase-correct, amplitude left to adapt |
| `angles` | kx | exact; `vertical` = k_z → k |
| `ghosts` | true | false for data deghosted in processing: A = −Δx·2ik_z / S (and the scalar operator changes sign) |
| `source_scale` | null | null → calibrated from the direct-wave model |
| `calib_band`, `calib_max_offset` | [8, 50] Hz, 1000 m | |
| `eps` | 1e-3 | stabilisation |
| `band` | [2, 5, 55, 60] Hz | taper |
| `antialias` / `antialias_offsets` | false / null | mask above c/(2Δx); `[h1, h2]` blends it out at far offsets (25 m grid) |

**`predict`** — M = P A P (one pass) or iterative. Inputs `datamatrix` and
`operator`. Output `pred.npy` (acquisition traces), `prediction.su`,
`prediction_qc.json` (fit to `mult` if present).

| key | default | |
|---|---|---|
| `iterations` | 0 | iterative SRME (acquisition grid only) |
| `correction_25d` / `v25d` | null / null | 2.5D correction for point-source data: (iω)^(−1/2) and √(2π·σ·c), σ = v·t/4 (v = water velocity by default). null = on when `dataset.propagation: 3d`; one-pass, order 1 only |
| `order` | 1 | 2 = higher-order term P A P A P, as an extra adapt regressor (`regressors: [pred, predict@ord2]`) |
| `left` | null | data matrix of a first pass's demultiple as left factor (second pass, M = P0 A P) |
| `edge_taper` | 0 m | taper of the surface sum at the line ends |
| `aperture.half_width` / `aperture.taper` | null / 200 m | midpoint-centred aperture of the surface sum (classic MCG aperture); null = full; one-pass only |
| `mcg` | [] | optional Multiple Contribution Gathers for `[{fldr, channel}, ...]`: `mcg.npy`, `mcg.json`, `mcg.su` (f2 = x_k, stacked trace with mark = 1) |

## Subtraction: `adapt` with passes

Inputs: `adapt.input` (the prediction), `adapt.target` (`direct` = direct-wave-removed
data, or `ingest` = raw fs), plus any other prediction named as a regressor.
Output: `matched`, `demult` (= fs − matched), per-pass `pass<i>_matched` /
`pass<i>_filters`, `passes.json`, SU files.

`adapt.passes` is a list. Each pass fits **one filter per regressor jointly** in
sliding windows:

| key | default | |
|---|---|---|
| `method` | l2 | `l1` = IRLS hybrid L1/L2 |
| `domain` | shot | `offset` = common-offset sections |
| `regressors` | [pred] | `pred`, `<step>[@variant]` (another prediction), `previous` (previous pass's matched prediction); suffix `:hilbert` = 90° rotation |
| `target` | data | `residual` = match the previous pass's residual; the result is added (cascade) |
| `filter_len` | 0.06 s | |
| `win_t` / `win_x` | 0.5 s / 32 traces | |
| `overlap_t` / `overlap_x` | 0.5 / 0.5 | |
| `damping` / `damping_floor` | 1e-3 / 1e-3 | floor relative to the gather-average energy (prevents fitting primaries with weak predictions) |
| `l1_iters` / `l1_eps` | 10 / 0.03 | L1 only |
| `tmin` `tmax` / `hmin` `hmax` | null | zone where the pass acts (s / m), cosine edges of `zone_taper_t` (0.1 s) / `zone_taper_h` (200 m); outside, a `data` pass keeps the previous matched prediction, a `residual` pass adds nothing |
| `max_gain` | null | per window: rms(matched) ≤ max_gain × rms(prediction); stops filters amplifying the prediction to fit primaries |
| `max_energy_ratio` | null | per window: rms(matched) ≤ ratio × rms(data) |
| `gain_mode` | total | `total`: whole matched output vs the first regressor; `each`: every regressor's contribution vs its own amplitude |
| `extra_damping` | 1.0 | damping multiplier for regressors after the first (e.g. 100 for an order-2 term: only the corrections the data clearly need) |

`adapt.subtract_scale` (default 1.0) weights the final subtraction:
demult = fs − scale × matched. `passes.json` reports how many windows each cap
limited.

Examples:

```yaml
adapt:
  passes:                        # zoned passes with a gain cap (recommended on Marmousi-II)
    - {domain: offset, win_x: 64, tmax: 2.6, zone_taper_t: 0.2, max_gain: 1.2}
    - {domain: offset, win_x: 96, filter_len: 0.04, tmin: 2.4, zone_taper_t: 0.2, max_gain: 1.2}
---
adapt:
  passes:                        # cascade: global match, then local on the residual
    - {name: global, win_t: 2.0, win_x: 114, filter_len: 0.04}
    - {name: local, target: residual, win_t: 0.4, win_x: 16}
---
adapt:
  passes:                        # joint fit of two predictions and a phase-rotated one
    - regressors: [pred, "predict@iter3", "pred:hilbert"]
---
adapt:
  passes:                        # shot domain, then re-match in common-offset sections
    - {win_x: 32}
    - {regressors: [previous], domain: offset, win_x: 24}
```

## QC

`qc.compare` lists adapt and/or predict steps (variants included) to evaluate side by
side. One mute is applied to every dataset: `qc.mute_curve`, else the first
water-bottom multiple from `dataset.water_depth`, else none.
- **Derived when null:** time windows (three after the mute), offset bands (three
  equal), plotted channels (four across the cable), edge width
  (⌈max offset / (2 × shot step)⌉).
- **Focus cases:** listed under `qc.focus`.

## Command line

```bash
srme <step> --config run.yaml [--variant V] [--set key=value ...] [--force] [--allow-stale]
srme run    --config run.yaml [--from STEP] [--to STEP] [--variant V] [--set ...]
srme status --config run.yaml [--verify]
srme init-config --fs FILE.su --name RUN [--gh ..] [--mult ..] [--direct-model ..] [--include profile.yaml] [--out run.yaml]
srme show-config --config run.yaml [--set ...]
```

`--set` takes YAML values; list items are addressed by index
(`adapt.passes.1.win_x=16`, `"qc.compare=[adapt, adapt@b]"`).

`run --variant V` writes every step in the range as `<step>@V` and rewires the inputs
inside the range to the `@V` outputs. Inputs outside the range keep pointing at the
base stages, so a variant can start anywhere in the chain and reuse what is upstream.
