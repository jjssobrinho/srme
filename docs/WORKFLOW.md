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
| `grazing_taper` / `grazing_eps` | null / null | `[θ1, θ2]` degrees: cosine taper of the k_x operator from 1 at θ1 to 0 at θ2 (instead of the hard evanescent cut), optionally with ε rising to `grazing_eps`. Tested on Marmousi: it does not remove the ρ(AP) > 1 modes, which are edge modes at 30–60° (THEORY 7); off by default |

**`predict`** — M = P A P (one pass) or iterative. Inputs `datamatrix` and
`operator`. Output `pred.npy` (acquisition traces), `prediction.su`,
`prediction_qc.json` (fit to `mult` if present).

| key | default | |
|---|---|---|
| `iterations` | 0 | iterative SRME (acquisition grid only) |
| `correction_25d` / `v25d` | null / null | 2.5D correction for point-source data: (iω)^(−1/2) and √(2π·σ·c), σ = v·t/4 (v = water velocity by default). null = on when `dataset.propagation: 3d`; one-pass, order 1 only |
| `order` | 1 | 2 = higher-order term P A P A P, as an extra adapt regressor (`regressors: [pred, predict@ord2]`) |
| `series_terms` | 1 | N-term SRME series M = Σ_{n≤N} (−1)^(n+1) P(AP)^n, exact up to order N (THEORY 7); each term cut to the record length; streamed over frequency blocks (memory independent of N). On Marmousi N = 3 is best (DESIGN.md) |
| `series_edge_damping` | null | `{length, value}`: weight of terms k ≥ 3 tapering to `value` over `length` m from each line end (tested on Marmousi: no gain) |
| `save_terms` | false | also write each term's gathers `term1.npy`… (unsigned, undamped) for QC |
| `left` | null | data matrix of a first pass's demultiple as left factor (second pass, M = P0 A P) |
| `edge_taper` | 0 m | taper of the surface sum at the line ends |
| `aperture.half_width` / `aperture.taper` | null / 200 m | midpoint-centred aperture of the surface sum (classic MCG aperture); null = full; one-pass only |
| `mcg` | [] | optional Multiple Contribution Gathers for `[{fldr, channel}, ...]`: `mcg.npy`, `mcg.json`, `mcg.su` (f2 = x_k, stacked trace with mark = 1) |

## Subtraction: `adapt`, a chain of adaptive steps

Inputs: `adapt.input` (the prediction), `adapt.target` (`direct` = direct-wave-removed
data, or `ingest` = raw fs), any other prediction named as a regressor, and optionally
`adapt.init` (a saved step of another adapt stage as the starting model).

`adapt.chain` lists adaptive **steps** in the order they run; the order is free, a step
may appear several times and any step may be first. Every step has the same contract
(`srme/adapt/steps/__init__.py`): it receives, for one gather, the data D (the
target), the current multiple model M (the prediction for step 0, the previous step's
matched multiples afterwards) and the gather's geometry, and returns the matched
multiples and QC diagnostics; P_est = D − matched. Steps are pure functions (no state,
no I/O, deterministic); the runner sorts the gathers, writes every step's result and
keeps the provenance.

Outputs:
- per step k, in `adapt[@variant]/<kk>_<step>/`: `matched.npy`, `p_est.npy`
  (= target − matched), `diagnostics.npz` (per-gather arrays: filters, gains,
  phases, energies, …), `gathers.json`, `step.json` (resolved parameters, spec hash,
  time, rms);
- final: `matched` (× `subtract_scale`), `demult` (= fs − matched), `data`
  (= target − matched, input of a second SRME pass), `chain.json`, `adapt_qc.json`,
  SU files.

| `adapt` key | default | |
|---|---|---|
| `domain` | shot | default gather domain: `shot`, `common_offset` (alias `offset`), `common_receiver` (gx = sx + cable side × \|h\|; fold varies along the line) |
| `chain` | one `l2_local` step | list of `{step, name, domain, params, zone, band, protect}`; steps: `l2_global`, `l2_local`, `l1_match`, `wavelet_unary_wiener`, `curvelet_match`, `curvelet_separation`; `[]` = no adaptive step (the prediction is subtracted as is) |
| `init` | null | `{stage: adapt@x, step: k}` (−1 = last): start from that saved step's matched multiples |
| `channels` | null | channel subset (tracf) for quick tests: only these traces are matched, the others keep the prediction. In `common_offset` sections a subset run equals the full run on those channels |
| `workers` | 1 | processes over gathers: each step runs its gathers in parallel (results identical to 1 worker, tested); the QC gate uses the same pool. Memory grows by about one gather's working set per worker |
| `subtract_scale` | 1.0 | demult = fs − scale × matched (final only) |

Options shared by every chain step:

| key | | |
|---|---|---|
| `name` | step name | label in `chain.json` and QC |
| `domain` | `adapt.domain` | gather domain of this step |
| `zone` | null | `{tmin, tmax, hmin, hmax, taper_t: 0.1, taper_h: 200, outside: model}`: the step acts inside (cosine edges inside the limits); outside, `model` keeps the incoming model, `zero` gives nothing |
| `band` | null | `{fmin, fmax, taper: 2}` Hz: the step sees the in-band D and M only; the out-of-band model passes through unchanged (matched = step(B D, B M) + (1 − B) M) |
| `protect` | null | `{curve: null, lead: 0.05, taper: 0.08}`: matched = 0 above the curve (offset m → time s); null curve = first water-bottom multiple from `dataset.water_depth` minus `lead` |

### Steps and their `params`

**`l2_local`** — the former adapt passes: one filter per regressor and per sliding window,
fitted jointly, blended with partition-of-unity tapers. Numerically identical to the
passes (regression test against the frozen implementation).

| param | default | |
|---|---|---|
| `method` | l2 | `l1` = IRLS hybrid L1/L2 |
| `regressors` | [model] | `model` (the incoming model), `pred` (the raw prediction), `<step>[@variant]` (another prediction); suffix `:hilbert` = 90° rotation |
| `target` | data | `residual`: match D − M and add the result to M (cascade) |
| `filter_len` | 0.06 s | |
| `win_t` / `win_x` | 0.5 s / 32 traces | |
| `overlap_t` / `overlap_x` | 0.5 / 0.5 | |
| `damping` / `damping_floor` | 1e-3 / 1e-3 | floor relative to the gather-average energy (prevents fitting primaries with weak predictions) |
| `l1_iters` / `l1_eps` | 10 / 0.03 | L1 only |
| `max_gain` | null | per window: rms(matched) ≤ max_gain × rms(regressor); filters scaled down |
| `max_energy_ratio` | null | per window: rms(matched) ≤ ratio × rms(data) |
| `gain_mode` | total | `total`: whole output vs the first regressor; `each`: every regressor vs itself |
| `extra_damping` | 1.0 | damping multiplier for regressors after the first |
| `gain_clip` | null | `[lo, hi]`: two-sided clip of each window's gain rms(matched)/rms(first regressor) |
| `smooth` | null | `[nx, nt]`: average the filters over neighbouring windows (live windows only) |
| `taper` | hann | estimation weights: `hann` (window bump) or `none` (uniform; one window covering the gather then equals `l2_global`) |
| `mu_rel` | 0 | ridge toward the identity filter (model unchanged), relative to the window data energy (THEORY 13.1) |
| `min_dof_ratio` / `bandwidth_hz` | null / null | set `win_t` so that independent samples / filter coefficients ≥ ratio (THEORY 13.2); bandwidth estimated from D if null |

**`l2_global`** — one filter per regressor for the whole gather (uniform weights):
`regressors`, `target`, `filter_len` (0.06 s), `damping` (1e-3), `extra_damping`, `mu_rel` (0).

**`l1_match`** — hybrid L1/L2 matching by IRLS (THEORY 13.4): `scope` (`global` | `local`),
the `l2_local` window and damping parameters, `l1_iters` (10), `l1_eps` (0.03), `mu_rel`
(0), `max_gain`. Primaries that the model cannot explain are down-weighted as outliers.

**`wavelet_unary_wiener`** — complex unary Wiener matching in an analytic log-Gabor
wavelet frame (after Ventosa et al. 2012; equations in THEORY.md section 11). Each trace is
split into scales from `fmin` to `fmax` with `voices` per octave. At every sample and
scale, one complex coefficient a(s,t,x) (gain + phase) is fitted over a Hann window of
`n_periods` periods × `n_traces` traces, then applied to the model's coefficients.

| param | default | |
|---|---|---|
| `voices` / `fmin` / `fmax` | 4 / 3 / 60 Hz | band scales f = fmax·2^(−s/voices) |
| `sigma` | 1/voices | Gaussian width in octaves (≥ 0.75/voices) |
| `pad_sigmas` | 6 | end padding, in time widths of the lowest scale |
| `n_traces` | 9 | trace window |
| `min_dof_ratio` | 30 | time window per scale such that independent samples ≥ 30 × free parameters (THEORY 13.2); null = `n_periods` |
| `n_periods` | 3 | time window = n_periods / f_s when `min_dof_ratio` is null |
| `taper` | hann | averaging window: `hann` or `box` (uniform) |
| `mu_rel` | 1.0 | a = (⟨D,M⟩ + μ)/(⟨M,M⟩ + μ), μ = mu_rel ⟨D,D⟩: pulls a toward 1 (model unchanged) where the model is weak; 0 = plain unary Wiener |
| `max_gain` / `gain_clip` | null / null | cap on \|a\| / `[lo, hi]` on \|a\| |
| `max_phase` | null | degrees, limit on arg a |
| `smooth` | null | `[m_t, m_x]`: extra average of a over m_t windows × m_x traces |
| `disable_hz` | null | scales (nearest centre) left untouched, a = 1 |
| `adapt_residuals` | false | also adapt the low- and high-pass residual bands (approximate near the trace ends) |
| `max_lag` | 0 s | integer-lag search ±max_lag before the unary fit, blended with smooth lag weights |
| `diag_full` | false | keep the full complex a(s,t,x) field (small tests only) |

Diagnostics per gather: per band, energy-weighted 5/50/95 % of |a| and arg a, the
clipped fraction, the model and matched energies, the mean lag, the window used
(`window_s`) and the achieved `dof_ratio` (`dof_capped` where the gather is too short). Decimated |a| and
arg a fields per band (`gain_bKK`, `phase_deg_bKK`, `lag_s_bKK`), the band centres and
the frame ripple.

**Curvelet steps** (THEORY.md section 12). Both work on 2D patches (`patch`
[traces, samples], default [64, 256]; `overlap` 0.5), blended with partition-of-unity
tapers. They use a curvelet-like wedge frame: radial × angular windows in (kx, f),
tight, NumPy only, real or complex. Shared params:

| param | default | |
|---|---|---|
| `nscales` / `nangles` | 5 / 8 | angles at the first directional scale, doubling every second finer scale |
| `complex` | true | analytic (complex) coefficients: smooth envelopes, phase |
| `scales` | null (all) | scale indices to process (0 = isotropic coarsest) |
| `angles` | null (all) | `[lo, hi]` degrees on the wedge dip (0 = flat, ±45 = one sample per trace) |
| `adapt_coarse` | true | process the coarsest scale (the lowest frequencies) |

Wedges that are not processed keep gain 1 (match) or go to the primaries (separation).

**`curvelet_match`** (linear, after Neelamani et al. 2010): one gain per wedge and
coefficient position, g = (S[C_D·conj(C_M)] + μ) / (S[|C_M|²] + μ), μ = `mu_rel` (1.0) ×
S[|C_D|²], averaged over `n_wavelengths` (10) dominant wavelengths of the wedge (or
`min_dof_ratio`) and pooled over ±`neighbours_angle` (1) adjacent angles; matched =
Cᵀ(g·C M). Params: `gain` (`complex` | `real`), `taper`, `max_gain`, `gain_clip`,
`max_phase`. Diagnostics include the window per wedge and its DOF ratio.
Diagnostics: energy-weighted mean gain and phase per wedge, with the wedge layout
(scale, angle, dip).

**`curvelet_separation`** (non-linear):
- `mode: threshold` (default; Herrmann et al. 2007): primaries = Cᵀ T(C D) with
  thresholds `lambda1` × |C M| (default 1.5, scalar or one per scale). `threshold`:
  `hard` (default; needs `lambda1` > 1), `soft` (biased: shrinks the primaries too) or
  `debiased` (least-squares refit of the hard support, `refit_iters` 10; measured worse,
  see THEORY 12.5).
- `mode: bayesian` (Wang et al. 2008): minimises λ1‖x1‖_w1 + λ2‖x2‖_w2 + ‖Cᵀ(x1+x2) − D‖² +
  μ‖Cᵀx2 − M‖² by monotone FISTA. Defaults: `lambda1` = `lambda2` = 0.2, `mu` 0,
  `iters` 20 (cap), `tol` 1e-4, `reweight` 0 (fixed weights), `eps` 1e-3,
  `output: multiples`. Diagnostics: summed objective per iteration, iterations used,
  convergence flag. It is 30–100× slower than the threshold mode and no better on the
  synthetics, so it is optional.

Both are meant after a linear match (`l2_*`, `wavelet_unary_wiener`). Their strength is
multiples whose prediction error differs by dip, which 1D filters cannot fit; see
DESIGN.md.

### Restart and starting points

`srme adapt --config C --from-step K` (also `srme run --from adapt --from-step K`)
reuses steps 0..K−1 of the existing output and recomputes from step K. It refuses
when those steps' specification (chained hash over the inputs, `init` and steps 0..K−1)
changed or the stage is stale; it implies `--force`. The final result is bitwise equal
to a full run. To try a different chain from any saved step, use `adapt.init`.

Examples:

```yaml
adapt:
  domain: common_offset
  chain:                         # zoned L2 steps with a gain cap (recommended on Marmousi-II)
    - {step: l2_local, params: {win_x: 64, max_gain: 1.2}, zone: {tmax: 2.6, taper_t: 0.2, outside: zero}}
    - {step: l2_local, params: {win_x: 96, filter_len: 0.04, max_gain: 1.2}, zone: {tmin: 2.4, taper_t: 0.2}}
---
adapt:
  chain:                         # industry-style: global, local, wavelet, curvelet
    - {step: l2_global, params: {filter_len: 0.06}}
    - {step: l2_local, params: {filter_len: 0.04, win_t: 0.4, win_x: 30}}
    - {step: wavelet_unary_wiener, params: {gain_clip: [0.5, 2.0], max_lag: 0.008}}
    - {step: curvelet_separation, params: {threshold: soft}, protect: {}}
---
adapt:
  chain:                         # cascade: global-like match, then local on the residual
    - {name: global, params: {win_t: 2.0, win_x: 114, filter_len: 0.04}}
    - {name: local, params: {target: residual, win_t: 0.4, win_x: 16}}
---
adapt:
  chain:                         # joint fit of two predictions and a phase-rotated one
    - params: {regressors: [model, "predict@iter3", "model:hilbert"]}
```

Migrating a former `adapt.passes` entry: `{step: l2_local, name, domain (offset →
common_offset), params: {all matching keys}, zone: {tmin, tmax, hmin, hmax, taper_t:
zone_taper_t, taper_h: zone_taper_h}}`; regressor `previous` → `model`; a zone on the
first `data` pass needs `outside: zero` (the passes kept nothing outside it).

## QC

`qc.compare` lists adapt and/or predict steps (variants included) to evaluate side by
side. With `qc.per_step: true` (default), every step of a compared adapt chain with
more than one step is also evaluated (`<stage>/<kk>_<step>`, demult_k = fs − matched_k),
with the change from the previous step (residual multiples, corr and energy ratio vs
gh) and what the step removed (matched_k − matched_(k−1): energy vs mult, corr with
gh = primary damage caused by that step): one row per step in `qc_summary.md`,
`metrics.json` → `chains`, and `figures/chain_*` (fs, demult and removed of every step,
fs's clip). One mute is applied to every dataset: `qc.mute_curve`, else the first
water-bottom multiple from `dataset.water_depth`, else none.
- **Derived when null:** time windows (three after the mute), offset bands (three
  equal), plotted channels (four across the cable), edge width
  (⌈max offset / (2 × shot step)⌉).
- **Focus cases:** listed under `qc.focus`.
- **Channel subset (`qc.channels`, tracf):** every metric, the paired comparison and the
  error QC use only those traces; the gate runs on the common-offset sections of those
  channels. Pair it with `adapt.channels` for quick tests.

### Do-no-harm gate (`qc.gate`)
With the `mult` and `gh` references, the QC reruns every step of each compared adapt chain
with the TRUE multiples as model on a few gathers (THEORY 13.3). A step passes when it
leaves that exact answer nearly unchanged; failing steps are flagged in `qc_summary.md`
(`metrics.json` → `gate`).

| `qc.gate` key | default | |
|---|---|---|
| `enabled` | true | |
| `ngathers` | 6 | central shot/receiver gathers, or common-offset sections spread over the cable |
| `max_residual_increase` | 0.05 | residual ≤ input + this |
| `min_e_ratio` | 0.96 | E(demult)/E(gh) (n/a when the primaries are negligible below the mute) |
| `gain_tolerance` / `max_phase_deg` | 0.05 / 5 | median effective gain and phase |

### Model-error QC (`qc.errors`)
With `mult` and `gh` (fs = gh + mult), the subtraction error is the model error:
P_est − gh = −(M_matched − mult) = −E. The QC therefore shows errors, not outputs:
aggressive subtraction looks cleaner even when it damages primaries. Computed shot by
shot (streaming), per time bin × offset bin, for every compared run and for its raw
prediction:

| metric | definition | reading |
|---|---|---|
| error ratio | rms(E)/rms(mult) | equals the residual multiples |
| leak corr | corr(E, gh) | > 0: primaries leaked into the model |
| leak energy | ⟨E,gh⟩²/⟨gh,gh⟩ / E(mult) | primary energy in the error |
| amp ratio | rms(M)/rms(mult) | |
| LS gain | ⟨M,mult⟩/⟨mult,mult⟩ | < 1 under-matching, > 1 over-matching |

Outputs:
- the tables by region and for the `qc.focus` cases;
- `figures/errors_maps_*.png` (maps) and `figures/errors_curves_*.png` (curves vs time
  and vs offset);
- E panels with ONE clip for all runs: `errors_shot_fldr*.png`, and
  `errors_offset_ch*.png` for channels 1, 30 and 110 by default;
- an |E_a| − |E_b| panel for a pair of runs, with its own clip;
- the paired block-bootstrap comparison of the runs on these metrics (`qc.paired`
  settings), overall and per focus case;
- the number of bins each run wins.

| `qc.errors` key | default | |
|---|---|---|
| `enabled` | true | |
| `time_bins` / `bin_s` | null / 0.3 s | bins from the mute to the end |
| `offset_bins` / `n_offset_bins` | null / 6 | |
| `channels` | [1, 30, 110] | common-offset error panels |
| `pair` | null | the two runs of the difference panel (default: first two) |

### Paired comparison (`qc.paired`)
With the references, every compared candidate is paired with a baseline (default: the
first of `qc.compare`) on the same shots of a region (default `centre`). The QC reports
the differences of residual multiples and E(demult)/E(gh), as ratios of summed energies,
with 95 % intervals from a moving-block bootstrap over shots. Neighbouring shots share
multiples, so blocks of `block_shots` (20) consecutive shots are resampled; `n_boot` 2000;
`seed` 0. It also reports the share of shots where the candidate beats the baseline.
Rank chains on differences whose interval excludes 0 (marked `*` in `qc_summary.md`).

## Command line

```bash
srme <step> --config run.yaml [--variant V] [--set key=value ...] [--force] [--allow-stale]
srme adapt  --config run.yaml --from-step K            # reuse chain steps 0..K-1
srme run    --config run.yaml [--from STEP] [--to STEP] [--variant V] [--set ...]
srme status --config run.yaml [--verify]
srme init-config --fs FILE.su --name RUN [--gh ..] [--mult ..] [--direct-model ..] [--include profile.yaml] [--out run.yaml]
srme show-config --config run.yaml [--set ...]
```

`--set` takes YAML values; list items are addressed by index
(`adapt.chain.1.params.win_x=16`, `"qc.compare=[adapt, adapt@b]"`).

`run --variant V` writes every step in the range as `<step>@V` and rewires the inputs
inside the range to the `@V` outputs. Inputs outside the range keep pointing at the
base stages, so a variant can start anywhere in the chain and reuse what is upstream.

## Using SRME in wiz

With `pip install -e ".[wiz]"` (or wiz installed next to srme), SRME registers one
wiz module per adaptive step through the `wiz.modules` entry
point (`srme/wizmod.py`); `wiz modules` lists them with source `srme`. Each module runs
`srme.adapt.steps.run_step` on every gather, so the steps, the `zone` / `band` /
`protect` wrappers and `primaries = data − matched` are exactly those of the `adapt`
stage. SRME's prediction itself is not a wiz module: predict with SRME, then match and
subtract in wiz.

`examples/wiz/marmousi_adapt.job` subtracts an SRME prediction from the Marmousi-II
shots in two steps (`WIZ_TEST_SU` = free-surface shots, `SRME_TEST_PRED` = SRME's
`predict/prediction.su`, same trace order):

```
in              file=$WIZ_TEST_SU merge=vec($SRME_TEST_PRED, TRACE, MODEL) match=fldr,tracf
sort            keys=fldr,offset
attributes add  name=wbm_twt units=ms type=f64 expr="1000*sqrt((4*450.9/1500)**2 + (offset/1500)**2)"
adapt_l2_local  model=MODEL out=M1 protect="wbm_twt-50" diag=$TMP/l2_local.csv
adapt_wavelet   model=M1 out=M2 primaries=PRIM drop=M1 diag=$TMP/wavelet.csv
qcamp           vector=TRACE from=wbm_twt to=wbm_twt+1500 out=rms_in
qcamp           vector=PRIM  from=wbm_twt to=wbm_twt+1500 out=rms_out
out             file=$TMP/marm_adapt.wiz
```

Its `PRIM` is bitwise identical to `p_est` of the last step of this SRME adapt stage
on the same input (`tests/test_wiz_job.py`, which runs both when the two variables are
set; about 7 min on the full line, the job with 1 worker and SRME with 4):

```yaml
data: {datasets: {fs: <WIZ_TEST_SU>, pred: <SRME_TEST_PRED>}}   # ingest reads both
adapt:
  input: ingest                  # the ingested prediction (ingest/pred.npy)
  target: ingest                 # the raw shots, as in the job (no direct-wave removal)
  domain: shot
  chain:
    - {step: l2_local, protect: {curve: <node at every |offset|>, taper: 0.08}}
    - {step: wavelet_unary_wiener}
```

`type=f64` keeps the protection time in double precision, as SRME has it. With the
default `f32` the time is rounded to ~1e-4 ms: PRIM then differs from SRME by at most
1e-6 of its peak amplitude, but 5 % of the samples (the small ones) miss a per-sample
relative tolerance of 1e-5. The
`wbm_twt` attribute is the hyperbola SRME uses for its default protection curve (first
water-bottom multiple, flat seafloor at `dataset.water_depth`), evaluated exactly per
trace; SRME's default curve samples it at 12 offsets and interpolates linearly (up to
~3 ms off between the nodes on Marmousi), hence the explicit per-offset curve above.

### Modules

| SRME step | wiz module |
|---|---|
| `l2_global` | `adapt_l2_global` |
| `l2_local` | `adapt_l2_local` |
| `l1_match` | `adapt_l1` |
| `wavelet_unary_wiener` | `adapt_wavelet` |
| `curvelet_match` | `adapt_curvelet_match` |
| `curvelet_separation` | `adapt_curvelet_sep` |
| any later step `x` | `adapt_x` |

Every module is 1:1 and needs gathers (sort first). Diagnostics: `rms_model`,
`rms_matched`, `rms_change` per gather at debug level (logger
`wiz.flow.<module>`) and their medians at the end; `diag=file.csv` (one row per gather:
key, ntr and every scalar diagnostic), `diag_npz=file.npz` (array diagnostics as
`<gather key>/<name>`).

### Parameters

| SRME (run YAML) | wiz job | |
|---|---|---|
| `adapt.target` (the data D) | `data=` (default `TRACE`) | any vector |
| `adapt.input` (the prediction) / the previous step's matched multiples | `model=` (default `MODEL`) | chain steps by passing `out=` of one module as `model=` of the next |
| step output `matched` / `p_est` | `out=` (required) / `primaries=` | new vectors |
| `params.*` | same names | fields in s (`filter_len`, `win_t`, `max_lag`, …) are given in **ms**; Hz, m, traces and dimensionless values unchanged; checked by the step's own validation |
| `params.regressors` | `regressors=VECTOR[:hilbert],...` | the `model=` vector stands for `model`; other vectors replace `pred` / `predict@x` (merge them in with `in merge=vec(...)`); default: the model vector |
| `zone: {tmin, tmax, hmin, hmax, taper_t, taper_h, outside}` | `zone_tmin= zone_tmax=` (ms) `zone_hmin= zone_hmax=` (m) `zone_taper_t=` (ms) `zone_taper_h=` (m) `zone_outside=model\|zero` | |
| `band: {fmin, fmax, taper}` | `band_fmin= band_fmax= band_taper=` (Hz) | |
| `protect: {curve, lead, taper}` | `protect=<expression, ms per trace>` `protect_taper=` (ms, default 80) | the lead is part of the expression (`wbm_twt-50`) |
| `domain` (per step or `adapt.domain`) | `sort keys=` before the module | shot: `fldr,offset`; common offset: `offset,sx`; common receiver: `gx,sx` |
| `adapt.workers` | `workers=` | process pool over gathers, results identical to 1 |
| `dataset.dt`, `t0` | from the stream | t0 from the dataset, else `delrt` (must be constant within a gather) |

Not expressible in the job (the SRME runner's bookkeeping, or no wiz equivalent):

- **The default protection curve** (12-node piecewise-linear `wb_multiple_curve`) is not
  an expression. Use the exact hyperbola, as above, or reproduce it with
  `attributes add name=wbm_twt file=curve.txt key=offset` (linear interpolation, constant
  beyond the ends, like SRME's; offsets must be ≥ 0, SRME uses |offset|).
- **`adapt.subtract_scale`** and the final products `demult` (= fs − matched) and
  `data` (= target − matched): the modules give `primaries = data − matched` with the
  scale 1; with a direct-wave-removed target the direct wave is not added back.
- **`adapt.channels`** (match a channel subset, the others keep the prediction): `in
  select=` drops the other traces instead of passing them through.
- **`adapt.init`** (start from another stage's saved step): read that step's matched
  multiples into a vector and pass it as `model=`.
- **Restart (`--from-step`)**, specification hashes, provenance and staleness checks.
- **Missing traces**: SRME zero-fills them in its [shot, channel] cube, so its gathers
  are complete; wiz gathers hold only the traces present, which changes the windows of
  `l2_local` and the trace averages near the gap.
- **`common_receiver` gathers** are keyed by gx computed from the geometry (shot x +
  cable side × |offset|); in wiz they are whatever `sort keys=gx,...` groups.
