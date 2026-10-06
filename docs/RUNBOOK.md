# RUNBOOK — 2D SRME on the Marmousi-II campaign

Run this after the 400-shot modelling campaign has finished and the SU files have
been regenerated. Timings are single-thread measurements on this laptop (taken
while the campaign was using the CPU), scaled up where noted. The flow and its
parameters are described in `docs/WORKFLOW.md`.

## 0. Setup (once)

```bash
cd /home/jdasilva/projects/srme
uv venv .venv && uv pip install --python .venv/bin/python -e '.[test]'   # already done
OMP_NUM_THREADS=1 .venv/bin/pytest                                      # ~4-5 min, all green
```

- Only `predict` (matrix products) benefits from BLAS threads.
- `regrid.workers` runs the interpolation in parallel.
- Use `OMP_NUM_THREADS=1` to reproduce the estimates below.
- Run every command from the project root. Outputs go to
  `srme_runs/<run.name>/<step>[@variant]/`.

## 1. Check the regenerated input (seconds)

```bash
D=/home/jdasilva/workspace/processing/marm_multiple_model
for f in fs gh mult; do .venv/bin/srme surange $D/marmousi_ii_shot_$f.su --ntr 300; done
ls -l $D/marmousi_ii_shot_{fs,gh,mult}.su        # each 170,726,400 bytes = 45600 x (240 + 4*876)
```

Expected: `45600 traces in file`, ns = 876, dt = 4000. The files present on
2026-10-05 had 27,360 traces (240 shots), i.e. 102,435,840 bytes.

## 2. Configs and order

All configs `include: ../profiles/marmousi_ii.yaml`, which holds the files, water
velocity and depth, wavelet, direct-wave model, and QC mute and focus cases. Each
config sets only what differs.

| run | config | shots | purpose |
|---|---|---|---|
| A | `configs/smoke40.yaml` | 40 (fldr 181–220) | pipeline check only: every shot is in the 60-shot edge zones |
| B | `configs/central160.yaml` | 160 (fldr 121–280) | quality check (40 centre shots); decide the parameters here; regridded |
| C | `configs/full.yaml` | 400 | production: regridded data matrix, one-pass SRME, L2 adapt |
| D (optional) | `configs/full_iter3.yaml` | 400 | iterative SRME (3 iterations) on the acquisition grid |
| — | `configs/current240*.yaml` | 240 | the current files (25 m with anti-alias mask / 12.5 m regridded) |

```bash
C=configs/central160.yaml
.venv/bin/srme run    --config $C                 # the whole chain, in order
.venv/bin/srme status --config $C --verify        # every stage "ok"
```

`srme run` runs `ingest → direct → nearoffset → [regrid] → datamatrix → operator →
predict → adapt → qc`. `regrid` is included when `datamatrix.input` is a regrid
step. `--from` and `--to` restrict the range; each step can also be run alone, e.g.
`srme adapt --config $C`.

### Testing parameters without redoing everything: variants

```bash
# one step, new parameters, side by side with the base output
.venv/bin/srme adapt --config $C --variant w64 --set adapt.passes.0.win_x=64
# the tail of the chain as a variant (inputs inside the range are rewired to @l1)
.venv/bin/srme run --config $C --from adapt --variant l1 --set adapt.passes.0.method=l1
# compare in one QC
.venv/bin/srme qc --config $C --variant cmp --set "qc.compare=[adapt, adapt@w64, adapt@l1]"
```

Rules:
- A stage never overwrites its output unless `--force` is given. The replacement
  is recorded in provenance.
- **Stale detection.** Each stage records the output hashes of the upstream
  versions it read.
  - Reading a stale stage fails with the rerun order. `srme status` lists stale
    stages and why.
  - `--allow-stale` overrides; the override is recorded in provenance.
  - An identical rerun does not invalidate anything.
- **Variants are independent stages.** Changing the base `direct` does not make
  `nearoffset@x` stale if that variant was built on `direct@x`.

## 3. Per-step estimates (full line, 400 shots)

| step | time | peak RAM | disk | main cost |
|---|---|---|---|---|
| ingest | < 1 min | ~0.5 GB | ~0.5 GB | read 3 × 171 MB, sha256 |
| direct | < 1 min | ~0.4 GB | ~0.17 GB | subtraction / mute, model-scale fit |
| nearoffset | 3–5 min | ~0.6 GB | ~0.17 GB | Radon on ~816 gathers (~0.15 s each) + hold-out |
| regrid | ~45 min / workers (≈ 8–12 min with 6 when the machine is free) | ~2 GB | ~0.7 GB (+0.43 GB with `write_su`) | ~2.8 s per CMP × ~920 CMPs |
| datamatrix | 1–2 min | ~1.5 GB | 0.7 GB (25 m) / 2.8 GB (12.5 m) | FFT + assembly |
| operator | seconds | small | small | calibration + A |
| predict, one pass | 1–2 min (25 m) / 7–10 min (12.5 m) | ~0.8 GB | ~0.5 GB | 423 frequency matrix products |
| predict, 3 iterations (25 m only) | 4–6 min | ~3.5 GB | ~0.7 GB | P, A·P, P0, update in RAM |
| adapt, per L2 pass | 2–3 min | ~0.8 GB | ~0.5 GB per pass + SU | ~0.27 s per gather (×N regressors²) |
| adapt, per L1 pass | 15–18 min | ~0.8 GB | as above | 10 IRLS solves per window |
| qc | 2–3 min per candidate | ~1 GB | < 50 MB | metrics + figures |

The 240-shot regridded run took 15 min end to end with 6 workers on the loaded
machine: regrid 11.6 min, predict 1 min, adapt 1 min, qc 0.5 min.

## 4. What to check after each step

### ingest — `geometry_qc.md`
Status OK. Expected: 45,600 traces; 400 shots × 114 channels; 0 missing; dx = 25 m,
origin 1025 m, 519 nodes; sx 4000–13975; gx 1025–13825; offset 150–2975;
cdp 201–1112; depths 7.5 m.

### direct — `direct_qc.json`
- `residual_db` around the direct arrival should be very negative.
- `fitted_factor` is the least-squares factor between the data and
  `scale × model`. Measured on the 240-shot files: **0.950**, which takes removal
  from −25.5 dB to −44.9 dB. Set `dataset.direct_model.scale_mode: fit` in the
  profile to use it.

### nearoffset — `nearoffset_qc.json`
- `misfit_median` < ~0.05.
- `holdout_err_median` / `_p90`: the real-data estimate of reconstruction error.
  The 240-shot files gave 12% / 43%.
- `unreconstructed` should be 0.

### regrid — `regrid_qc.json`
`holdout_offset` and `holdout_midpoint`: errors per band (5–30 / 30–45 / 45–60 Hz)
for twice the real gaps, so they are upper bounds. The 240-shot files gave
offset 27 / 32 / 46% and midpoint 10 / 12 / 20%.

### operator — `operator.json`
- `calibration.delay_s` ≈ 0 and `misfit_ricker` small. If not, set
  `dataset.wavelet.type: estimated`.
- On the acquisition grid, consider the anti-alias mask (`operator.antialias`) above
  30 Hz, or regrid.

### predict — `prediction_qc.json`
`fit_to_mult` (diagnostic): |a(f)| roughly flat, phase ≈ 0°, and `time_corr`
(0.867 on the 240-shot files with the anti-alias mask). Prediction fidelity
corr(pred, mult) over all shots, as QC reports it:

| run | QC pred fidelity |
|---|---|
| 240-shot, 25 m | 0.839 |
| 240-shot, 25 m + anti-alias | 0.863 |
| 240-shot, 12.5 m regridded | 0.865 |

### adapt — `passes.json`, `adapt_qc.json`
Per pass: target, matched and residual rms. In a cascade, the residual should
decrease pass by pass.

### qc — `qc_summary.md`, `metrics.json`, `figures/`
- Residual multiples, corr and energy ratio vs `gh`, and matched/pred fidelity,
  per candidate, region, window and offset band.
- `left_edge` (line start, cable side) is always much worse: there is no data
  there for the bounce points.
- The energy ratio demult/gh in the centre at 1.1–2.5 s was 0.70–0.85 on the
  240-shot files. That is primary damage from adaptive subtraction, and it is the
  main limit there.

## 5. Parameter decisions to make on run B (central160)

1. **Adaptive subtraction** (main limit seen on the 240-shot files: primary damage).
   Each item is an `adapt` variant on the same prediction, compared in one QC.
   - Wider windows / shorter filters:
     `--set adapt.passes.0.win_x=64 --set adapt.passes.0.filter_len=0.04`.
   - A cascade: a long-window global pass, then a short-window residual pass
     (`target: residual`).
   - An extra `pred:hilbert` regressor for phase errors.
   - `method: l1`.
   - `domain: offset` (match in common-offset sections).
2. **Grid.** Regridded (default in B/C) against the 25 m grid with the anti-alias
   mask.
3. **Wavelet.** `ricker` vs `estimated`, and direct-model `scale_mode: fit`.
4. **Iterative SRME** (run D). Compare its `predict@…:p0` row and its adapted result.

## 6. Final products

`srme_runs/<run>/adapt/demult.su` and `matched.su`, and
`srme_runs/<run>/predict/prediction.su`. They are in the original trace order with
bit-exact original fs headers. The regridded input is `regrid/gathers.su` if
`write_su` is set; its headers are rebuilt, with sx/gx in decimetres and
`scalco = −10`.

Every stage directory holds `provenance.json` (input and output sha256, upstream
stages, full config, code version, timings), `config.resolved.yaml` and
`stage.log`. To clean up: `rm -r srme_runs/<run>`.
