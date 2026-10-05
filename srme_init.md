# Task: build a production-style 2D SRME flow (ingest → precondition → predict → adapt/subtract → QC)

## Constraints — read first

- **Do NOT run anything heavy.** A 400-shot finite-difference modeling campaign is currently using all CPU on this machine and will run for ~1–2 more days. Develop and test ONLY on small synthetic fixtures. The whole unit-test suite must run in under ~2 minutes, single-threaded (set OMP_NUM_THREADS=1 / MKL_NUM_THREADS=1 in the test config).
- **Do not touch the modeling project.** Do not run `scons`, do not write anything in the modeling directory, and do not load the full SU files. You MAY read the headers of the first few hundred traces of an existing SU file to confirm the geometry (equivalent of `surange`), nothing more. The SU files will be regenerated when the campaign finishes.
- Deliverable for now: a tested codebase plus a documented run plan (exact commands, expected memory/time per stage) that I will execute myself after the campaign ends.

## Context

2D streamer synthetic over Marmousi-II, modeled with Madagascar's `sfawefd2d` (acoustic,
constant density, finite differences, 2D wave equation). For each shot there are three
datasets with identical geometry:

- `marmousi_ii_shot_fs.su`: free surface. Primaries + ghosts + surface-related multiples
  + internal multiples. SRME INPUT.
- `marmousi_ii_shot_gh.su`: same data WITHOUT surface-related multiples (ghosts and internal multiples kept). GROUND TRUTH for the ideal demultiple result.
- `marmousi_ii_shot_mult.su` = fs − gh: surface-related multiples only. GROUND TRUTH for the multiple prediction.
- `shotwat.rsf` (Madagascar RSF, [876 t, 114 ch]): direct-wave model in the mirror
  formulation; the direct wave in fs equals 0.5 × shotwat × 1e6 (shotwat is NOT scaled by 1e6; the SU data are). Same for every shot (depends on offset only).

Path: `/home/jdasilva/workspace/processing/marm_multiple_model` (make it a config value).

## Geometry and format (final campaign; always derive from headers, never hard-code)

- Native little-endian SU (240-byte header + float32). ns = 876, dt = 4 ms (3.5 s).
- End-on streamer, cable BEHIND the source (receivers at x < sx): 114 channels every 25 m,
  offset 150 m (channel 1) to 2975 m (channel 114); gx = sx − offset.
- 400 shots every 25 m, sx = 4000 to 13975 m; 45600 traces per file.
- Sources and receivers on the SAME 25 m grid (gx from 1025 to 13825 m) → direct
  data-matrix formulation (Verschuur); ~519 surface grid positions.
- Headers: tracl, fldr (shot 1–400), tracf (channel 1–114), offset, sx, gx,
  cdp = (sx+gx)/25 (201–1112), all in metres with scalco = 1; gelev = −75, sdepth = 75 with scalel = −10 (source and cable at 7.5 m).
- Expected surange: tracl 1–45600, fldr 1–400, tracf 1–114, cdp 201 1112 (314 − 999),
  offset 150 2975, sx 4000 13975, gx 1025 13825 (3850 − 11000), ns 876, dt 4000.
- Water 1.5 km/s, flat seafloor at h ≈ 450.9 m, then a 100 m hard layer at 2.2 km/s
  (R ≈ +0.19 top, −0.14 base). First water-bottom multiple: t0 ≈ 1.192 s.
- Source: zero-phase Ricker, 18 Hz peak. The EFFECTIVE wavelet includes source and receiver ghosts at 7.5 m (τ = 10 ms, factor [2 sin(π f τ)]²): effective peak ~22–25 Hz, little energy below 10 Hz, nothing useful above ~55 Hz.
- 2D modeling: do NOT apply the 3D→2D √(iω) / 2.5D correction.

## Architecture: independent stages with file contracts

Python package (numpy, scipy, matplotlib, pyyaml; pytest for tests). One CLI with subcommands; each stage reads only files on disk, writes only files on disk, and records provenance (input file hashes, full config, code version, timestamp) next to its outputs. A stage can be rerun alone. Intermediate store: numpy `.npy` memory-mapped arrays + a JSON/YAML metadata sidecar (axes, sampling, geometry table). Final products in SU with the original headers.

### Stage 1 — `ingest` (I/O)
- SU reader/writer (own numpy implementation with a documented 240-byte header map; handle
  endianness, scalco/scalel, int/float header fields). Round-trip exactness required.
- Builds the gather cube [shot, channel, time] + a geometry table (sx, gx, offset, cdp per
  trace); validates geometry (regular grid, missing/duplicate traces, sorting) and writes a geometry QC report.
- Tests: SU write→read round trip (bit-exact data and headers); scaler handling; a geometry validator that catches injected errors (missing trace, wrong spacing, duplicates).

### Stage 2 — `precondition`
Separate, individually testable sub-steps:
- **Direct-wave removal**: exact option from `shotwat` (0.5 × 1e6 × shotwat) and a mute option.
- **Near-offset reconstruction** (0–125 m, including zero offset): implement e.g. parabolic or hyperbolic Radon in CMP gathers (or NMO + extrapolation); document assumptions and limits.
  Critical for SRME.
- **Reciprocity**: trace(s, r) = trace(r, s) (same depth, same type) to fill positive offsets; flag edge gaps where no shot exists at the receiver position.
- **Data-matrix assembly**: P(x_r, x_s, ω) on the 25 m grid, with ≥2× time zero-padding to
  avoid wrap-around; frequency-by-frequency streaming so memory stays bounded.
- Tests: reciprocity mapping on a toy geometry; Radon reconstruction of synthetic hyperbolic events with near offsets removed (error below a stated threshold); exact direct-wave removal on a synthetic where the direct wave is known; data-matrix assembly/indexing.

### Stage 3 — `predict` (multiple prediction)
- M(ω) = P(ω) · A(ω) · P(ω) per frequency (Nx×Nx matrix product, up to ~60 Hz), with the
  free-surface sign (R = −1) included in the operator.
- A(ω): (a) global scalar to be absorbed by adaptive subtraction; (b) deterministic, from the 18 Hz Ricker and vertical ghosts at 7.5 m, i.e. the inverse of (wavelet × source ghost × receiver ghost), stabilized with ε at low frequencies. P·P introduces an extra ghost pair at the surface reflection point; A(ω) accounts for it.
- One-pass SRME first; iterative SRME (P0 ← P − A·P0·P) as an option.
- Tests WITHOUT wave modeling, using the data-matrix algebra: build a random reciprocal
  (symmetric) multiple-free matrix P0(ω) with spectral radius < 1, generate the data with
  free-surface multiples analytically, P = P0 (I − A P0)^{-1}, then check that (i) the
  first-order prediction equals A P P to machine precision, (ii) iterative SRME recovers P0,
  and (iii) the frequency↔time wrapper introduces no wrap-around. Add a 1D (single trace)
  water-layer reverberation test with an analytic answer.

### Stage 4 — `adapt` (adaptive matching and subtraction)
- L2 least-squares matching filters in sliding time–offset windows (filter length, window
  size, overlap/taper configurable); outputs the matched prediction and P − matched.
- Optional later: L1 / constrained variants.
- Tests: known filter recovery (M_true = f ∗ M_pred + noise); subtraction on synthetic
  primaries + multiples where primaries are orthogonal to the prediction; check that primary
  leakage stays below a threshold; window/taper reconstruction is exact for identity filters.

### Stage 5 — `qc` (metrics and figures, also usable on any stage output)
- Applies the SAME mute to every compared dataset: mute above the first water-bottom multiple
  (the reference `mult` has ~5.7 % (−25 dB) numerical residual before ~1.2 s, which is model
  error, not multiples). Mute curve, offset (m) → time (s): 150→1.147, 500→1.188,
  1000→1.316, 1500→1.506, 1680→1.586, 2000→1.731, 2500→1.959, 2975→2.175; ~80 ms taper.
- Metrics per time window and per region (line edges vs centre, since edge shots have
  incomplete aperture): residual multiples = rms(demult − gh)/rms(mult); primary damage =
  correlation and energy ratio between demult and gh; prediction fidelity = correlation of
  matched prediction with mult. Output JSON.
- Figures with a COMMON clip across compared panels: fs | prediction | matched | mult |
  demult | gh | demult − gh, for shot gathers and common-offset sections (channels 1, 30, 110),
  plus average spectra.
- Specific test case to report: on channel 1 there are strong peg-legs at ~3.24–3.37 s
  (flat primaries at ~2.65–2.78 s delayed by the water-layer round trip, ~0.59 s, reversed
  polarity), poorly separable by moveout.
- Tests: metric functions on inputs with known answers; the mute matches the curve.

## Working style

- Before writing code, show me the plan: package layout, file contracts between stages,
  config schema, and the main design decisions (near-offset reconstruction method, operator A,
  adaptive filter design). Wait for my OK.
- Industry conventions: one config file (YAML) per run, structured logging, provenance for
  every output, idempotent stages, no stage silently overwriting another stage's outputs,
  outputs in a separate run directory (e.g. `srme_runs/<run_name>/<stage>/`).
- At the end, give me a RUNBOOK: the exact command for each stage on the real data, expected
  memory and runtime per stage for 400 shots (estimate; do not measure on the real data now),
  and a recommended order — first a smoke run on ~40 central shots, then the full line.
