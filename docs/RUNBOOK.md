# RUNBOOK — 2D SRME on the Marmousi-II campaign

Run this after the 400-shot modelling campaign has finished and the SU files
have been regenerated. Everything here is an **estimate**. Nothing was run on the
real data. Timings come from single-thread measurements on this laptop while
the campaign was using the CPU, plus scaling from the synthetic tests.

## 0. Setup (once)

```bash
cd /home/jdasilva/projects/srme
uv venv .venv && uv pip install --python .venv/bin/python -e '.[test]'   # already done
OMP_NUM_THREADS=1 .venv/bin/pytest                                      # ~1-2 min, all green
```

The stages are single-process. The only part that benefits from BLAS threads is
the matrix products in `predict`. Once the machine is free you can set
`export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`. Use `OMP_NUM_THREADS=1` to
reproduce the estimates below.

To record peak memory per stage, prefix the commands with
`/usr/bin/time -v` and read "Maximum resident set size".

Run every command from the project root: the run directory is
`srme_runs/<run.name>/<stage>/`, relative to it.

## 1. Check the regenerated input (seconds)

```bash
D=/home/jdasilva/workspace/processing/marm_multiple_model
for f in fs gh mult; do .venv/bin/srme surange $D/marmousi_ii_shot_$f.su --ntr 300; done
ls -l $D/marmousi_ii_shot_{fs,gh,mult}.su        # each 170,726,400 bytes = 45600 x (240 + 4*876)
```

Expected: `45600 traces in file`, ns = 876, dt = 4000, and the header ranges of
the first 300 traces as before. The files present on 2026-10-05 had 27,360
traces (240 shots). If the size is still 102,435,840 bytes, the files have not
been regenerated yet.

## 2. Recommended order

| step | config | shots | purpose |
|---|---|---|---|
| A | `configs/smoke40.yaml` | 40 (fldr 181–220) | pipeline check only: every shot is within the 60-shot edge zone, so the demultiple numbers will look poor |
| B | `configs/central160.yaml` | 160 (fldr 121–280) | quality check: 40 shots outside the edge zones; decide the parameters here |
| C | `configs/full.yaml` | 400 | production one-pass SRME + adaptive subtraction |
| D (optional) | `configs/full_iter3.yaml` | 400 | iterative SRME (3 iterations) for comparison |

Each step is the same five commands with a different config:

```bash
C=configs/smoke40.yaml        # then central160, full, full_iter3
.venv/bin/srme ingest       --config $C
.venv/bin/srme precondition --config $C
.venv/bin/srme predict      --config $C
.venv/bin/srme adapt        --config $C
.venv/bin/srme qc           --config $C
.venv/bin/srme status       --config $C --verify      # all "ok"
```

Rules:
- A stage refuses to overwrite its own output. Use `--force` to replace it. The
  replacement is recorded in the new `provenance.json`.
- **Stale stages are detected.** Each stage records the output hashes of the
  upstream versions it consumed. If an upstream is rerun and its outputs change,
  every stage downstream of it is stale.
  - A stage refuses to read a stale input. The error names the stages to rerun,
    in order.
  - `--allow-stale` overrides the refusal. The override is recorded in
    provenance as `stale_upstream_allowed`.
  - A rerun that reproduces identical outputs does not invalidate anything.
- `srme status --config $C` shows each stage as ok / stale (with reasons) /
  missing, and the rerun order. It exits with status 1 if anything is stale.
  `--verify` also re-hashes every output file, to catch files modified after the
  stage finished.
- To compare parameter variants (e.g. iterative, edge taper, adapt windows),
  copy the config and give it a new `run.name`. Rerunning ingest +
  precondition costs about 5 min on the full line.

**Regridded variant (recommended for the aliasing above 30 Hz).** Set
`precondition.regrid.factor: 2` (see `configs/current240_fine.yaml`). It adds about
45 min of interpolation for 400 shots on one core (`regrid.workers: N` divides
it), about 2.8 GB of disk for the data matrix, and makes predict about 8× slower
(~7–10 min). It is one-pass only.

## 3. Per-stage estimates (full line, 400 shots, 1 thread)

| stage | time | peak RAM | disk written | main cost |
|---|---|---|---|---|
| ingest | < 1 min | ~0.5 GB | ~0.5 GB (3 cubes + headers) | read 3 × 171 MB, sha256 of inputs |
| precondition | 3–5 min | ~1.0 GB | ~0.9 GB (`pre` 168 MB, `P_f` 702 MB) | Radon on ~816 gathers at ~0.15 s, plus hold-out on every 10th |
| predict, one pass | 1–2 min | ~0.8 GB | ~0.5 GB (+0.7 GB if `save_matrix`) | 423 frequencies × (519×400)·(400×400) complex products, ~0.11 s each |
| predict, 3 iterations | 4–6 min | ~3.5 GB | ~0.7 GB | P, A·P, P0 and the update held in RAM (complex64) |
| adapt, L2 | 2–3 min | ~0.6 GB | ~0.7 GB (2 cubes + 2 SU) | ~0.27 s per gather |
| adapt, L1 | 15–18 min | ~0.6 GB | ~0.7 GB | ~2.4 s per gather (10 IRLS solves per window) |
| qc | 2–3 min | ~1 GB | < 50 MB | metrics ~0.06 s/shot per pass × 3 passes (metrics + 2 focus cases), figures ~1 min |

Totals per run: about 15 min and about 3 GB of disk (one pass). On 160 shots,
roughly 40% of these numbers; on 40 shots, roughly 10%.

## 4. What to check after each stage

### ingest — `srme_runs/<run>/ingest/geometry_qc.md`
- Status OK. Expected summary values:

  | item | expected |
  |---|---|
  | traces | 45,600 |
  | shots / channels | 400 / 114 |
  | missing traces | 0 |
  | grid | dx = 25 m, origin 1025 m, 519 nodes |
  | sx | 4000–13975 m |
  | gx | 1025–13825 m |
  | offset | 150–2975 m |
  | cdp | 201–1112 |
  | depths | 7.5 m (source and receiver) |

- Any `error` stops the stage. The partial output with the report stays in
  `srme_runs/<run>/.ingest.tmp-*`.

### precondition — `precondition_qc.json`
- `direct.ratio_db`: far below −60 dB (exact removal). If it is near 0 dB, the
  0.5e6 scale or the shotwat channel order is wrong.
- `nearoffset.misfit_median` < ~0.05, and `holdout_err_median` / `_p90`: the
  real-data estimate of near-offset reconstruction error (about 5% on synthetics).
- `nearoffset.reconstructed_shot`: the targets reconstructed in the shot domain,
  about the last 10 shots × 6 offsets. `unreconstructed` should be 0.
- `coverage.shot_nodes`: gaps only at the ends.

### predict — `operator.json`, `prediction_qc.json`
- **`calibration`.** `delay_s` should be ≈ 0 and `misfit_ricker` small (< ~0.1).
  - A delay of a few ms or more, or a large Ricker misfit, means the FD source
    is not a zero-phase Ricker at t = 0. Rerun predict with `wavelet: estimated`
    under a new run name.
- **`fit_to_mult`** (diagnostic only): the prediction fitted to the true multiples,
  frequency by frequency.
  - A roughly flat amplitude |a(f)| over 10–50 Hz with phase near 0° means the
    operator is right. One pass gives |a| < 1 (higher orders overpredicted).
  - A phase slope means a time shift. About ±90° means a missing or extra iω.
    About 180° means a sign error.
  - `time_corr`: synthetics gave about 0.95 (one pass).
- Iterative only: `iterations.relative_update` should decrease monotonically.

### adapt — `adapt_qc.json`
- **`filter_gain_median`** (the L2 norm of the window filters). The synthetic run
  gave a median of 0.33 and a 5th–95th percentile range of 6e-6 to 1.8. Many
  windows hold little multiple energy, which pulls the median down; windows
  dominated by multiples sit around 1.
  - With the deterministic operator, a 95th percentile ≫ 10 points to a
    calibration problem (check `operator.json`).
- **`windows_without_prediction`**: 0 on the synthetic run.

### qc — `qc_summary.md`, `metrics.json`, `figures/`

The headline numbers are residual multiples in the `centre` region, all windows:

| result | synthetic analytic layer |
|---|---|
| input | 1.0 |
| one pass + adapt | 0.06–0.10 |

Marmousi-II is far more complex, so expect larger values.

- **`left_edge`.** This is the start of the line, where the cable trails the
  source. It will be much worse: up to no improvement at the first shots. This is
  missing data, not a bug.
- **`right_edge`.** Mildly worse than the centre.
- **Primary damage.** `corr_with_gh` close to 1 and `energy_ratio_to_gh` close to
  1 in the centre.
- **Focus `pegleg_ch1`** (3.20–3.40 s, channel 1): residual multiples.
- **Focus `primaries_ch1`** (2.60–2.80 s): primary damage. Expect some damage
  here: these peg-legs cross the primaries with little moveout difference, and
  the synthetic estimate for L2 is ~10–15%.
- **Figures.**
  - `offset_ch001/010/060/110.png` and `shot_fldr*.png`: common clip. Look at the
    `demult − gh` panel.
  - `focus_*.png`.
  - `spectra.png`: demult should follow gh, and the residual should be well below.
  - `residual_per_shot.png`: the edge boundaries are dotted.

## 5. Parameter decisions to make on run B (central160)

1. **Operator.** `angles: kx` (default, exact) vs `vertical`, only if the k_x run
   shows problems. `wavelet: ricker` vs `estimated` (see the calibration check).
2. **Adaptive windows.** The default is 0.5 s × 32 traces with a 60 ms filter.
   - If `primaries_ch1` damage is too high, try `win_x: 48` or 64, or
     `filter_len: 0.04`.
   - If residual multiples are too high, try `filter_len: 0.08`.
   - **L2 vs L1:** run `adapt.method: l1` as a variant on central160. Compare
     the `centre` residual multiples and the `primaries_ch1` / `pegleg_ch1`
     focus metrics. L1 is expected to help only where primaries are much
     stronger than the multiples, and to leave more multiples elsewhere
     (DESIGN.md).
   - Each variant is a new run name.
3. **Iterative SRME (run D).** Compare the `p0` row in `qc_summary.md` (no
   adaptive step) with one-pass + adapt. Also consider `demult` from run D,
   i.e. the iterative prediction adapted.
4. **Edge taper** (optional). `predict.edge_taper: 100` on central160. It was
   neutral to harmful on the analytic layer (DESIGN.md), so keep it off unless
   the line-end arcs are clearly reduced in `offset_ch*.png` without raising
   centre residuals.

## 6. Final products

`srme_runs/full/adapt/demult.su` and `matched.su`, and `srme_runs/full/predict/prediction.su`.
They are in the original trace order with bit-exact original fs headers (byte
order as input). Every stage directory holds `provenance.json` with input and
output sha256 hashes, the full config, the code version (git commit and dirty
flag) and timings, plus `config.resolved.yaml` and the JSON-lines `stage.log`.

To clean up after a run: `rm -r srme_runs/<run>` (about 3 GB for the full line).
