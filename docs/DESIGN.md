# Design notes

Step names and configuration keys follow `docs/WORKFLOW.md` (flow restructured into
independent steps on 2026-10-05). The preconditioning sections below correspond to the
steps `direct`, `nearoffset`, `regrid` and `datamatrix`; the operator to `operator`.

## Stage 2 — precondition

### Direct wave
`exact` (default): `pre = fs - 0.5e6 * shotwat`. Exact up to float32 rounding.
`direct_qc.json` (step `direct`) reports the rms ratio in a window around the
direct arrival (h/1500 − 0.05 … +0.10 s, offsets ≤ 1000 m). On the real data
this should be far below −60 dB; if not, the scale or channel order is wrong.
`mute` is a generic fallback (linear mute at |h|/v + shift).

### Near-offset reconstruction (0–125 m)
NMO with the **water velocity** (1500 m/s, the slowest in the model) followed by
a high-resolution parabolic Radon fitted on measured offsets 150–1000 m and
evaluated at 0–125 m. The data are then inverse-NMO'd, but only the reconstructed
traces; measured traces are never modified.

- Domain: CMP gathers. In this end-on geometry a CMP holds a single offset
  parity at 50 m steps, so even CMPs miss 0/50/100 m and odd CMPs miss
  25/75/125 m. Each target trace is predicted from its own CMP.
- Fallback: when a CMP has fewer than `min_fold` (8) measured traces in the
  fit range, the target is predicted from its shot gather instead (flag 3).
  With a 1000 m fit range this affects the **last ~10 shots** of the line, whose
  CMPs would need shots beyond the line end.
- Why water velocity: every event is then over-corrected (residual moveout
  q ≤ 0), so the q range [−0.40, +0.05] s at h_ref = 1000 m covers all events.
  With a faster NMO velocity, slow events such as the multiples fall outside q
  (tested: the error rose from about 1.5% to 13–25%).
- Radon: per-frequency damped least squares in data-space form (nh × nh
  systems). IRLS model weights from the frequency-summed model energy give
  high resolution (3 iterations). q is sampled at 1/(2 fmax), i.e. 2×
  oversampled relative to the alias limit.
- Accuracy on synthetics (hyperbolic events at t0 0.6–2.3 s, v 1500–2400 m/s,
  20 Hz Ricker, both polarities):
  - single CMP: about 1.5% rms error on the missing traces (test threshold 3%);
  - full gathers at campaign size: 1.2–1.9% per shot.
- Hold-out QC (run on the real data too): every 10th CMP is refit without its
  three nearest measured traces, and the prediction error on them is reported.
  This is a harder extrapolation (150 m from 300 m); about 5% on synthetics.
- Limits: assumes events are approximately parabolic after NMO within 1000 m.
  Apex-shifted energy (diffractions, steep dips, mostly in the deep Marmousi
  section) and rapid amplitude changes near zero offset are not represented.
  Zero offset is pure extrapolation. The fallback shot gathers assume
  apex-at-source moveout.

### Reciprocity and data matrix
`P[r, s]`, with rows = all surface grid nodes (25 m) and columns = shots:
- receivers behind the source are filled directly from the gather;
- receivers ahead are filled by reciprocity from the shot located at the
  receiver node, P(x_r, x_s) = P(x_s, x_r). This holds here because sources and
  receivers are at the same depth (7.5 m) and are the same type (pressure).
- Entries with no shot at the receiver node are flagged `gap`; entries beyond the
  maximum offset are flagged `outside_aperture` (`dm_flags.npy`).

On the shot-node block P[K, S] the matrix is symmetric by construction.
The time axis is zero-padded to nfft ≥ 2·ns (876 → 1760). Frequencies 0–60 Hz
are stored (about 423 bins at df ≈ 0.142 Hz) as complex64 `P_f[f, r, s]`, written
in frequency blocks.

Estimated full-line cost (400 shots, single-threaded):

| Item | Estimate |
|---|---|
| Radon | about 0.15 s × ~816 gathers, plus hold-out ≈ 2–3 min |
| Peak RAM | about 1 GB |
| `P_f` on disk | about 0.7 GB |

## Stage 3 — predict

### Operator
Data P = S(f) · G_fs: a point source with signature S at depth d, pressure
receivers at depth d, and G_fs the 2D Green's function with the free surface.
The surface-related multiples satisfy exactly

    P − P0 = P0 A P,   A(f, kx) = −Δx · 2ik_z / ( S(f) · [2i sin(k_z d)]² )

with A applied along the inner (surface) coordinate of the right-hand factor by
FFT. This was verified to ~1e-3 against an analytic image-method water layer
(H = 450 m, R = 0.5, d = 7.5 m, Δx = 25 m) at 8/15/25 Hz and offsets 0/1/2.5 km
(`tests/test_predict.py`). The terms:

- **−1:** free-surface reflection coefficient.
- **Δx:** the surface integral (shot spacing).
- **2ik_z:** the 2D Rayleigh/dipole factor, G(mirror path) = 2ik_z ∫ G G dx,
  checked numerically. This is the full iω of a true 2D experiment, not the
  3D→2D √(iω), and no 2.5D correction is applied.
- **[2i sin(k_z d)]²:** the receiver ghost of the left leg and the source ghost
  of the right leg at the surface reflection point. It must be the
  surface-referenced (symmetric) form. The causal form (1 − e^{−2ik_z d})² gives
  a constant 2d/c = 10 ms time shift (tested).
- **S:** the source signature in data units (numpy DFT convention). It is
  calibrated from `0.5e6 · shotwat` against the analytic direct field
  G(h) − G(√(h² + 4d²)), offsets ≤ 1000 m, band 8–50 Hz:
  - `wavelet: ricker` uses s · Ricker(18 Hz) with the fitted scale s;
  - `wavelet: estimated` uses the per-frequency complex estimate.

  `operator.json` reports s, the delay (phase slope), and both misfits. On the real
  data the delay should be ~0 and the Ricker misfit small. If not, the FD source
  is not a zero-phase Ricker at t = 0: use `estimated`.

Options:

- **`angles: kx`** (default) is exact.
- **`angles: vertical`** (k_z = k) under-predicts at offset: about −10% at 1 km and
  −30–40% at 2.5 km, left to adaptive subtraction.
- **`operator: scalar`** = +Δx · 2ik · a0. It is phase-correct, because S·ghost²
  is real and negative for a zero-phase wavelet; the amplitude spectrum is left
  to adaptive subtraction. A plain scalar without 2ik rotates the prediction by
  90° (correlation 0 on the synthetic).

Stabilisation: 1/D → conj(D)/(|D|² + ε·max|D|²) with ε = 1e-3, times a band
taper of 2–5 Hz and 55–60 Hz. The evanescent region |k_x| ≥ k is zeroed.
Spatial aliasing: with Δx = 25 m, k_x Nyquist corresponds to vertical 30 Hz.
Above that, steep-angle energy is aliased in the data and the operator alike.

### Spatial aliasing of the surface sum (found on the 240-shot run, 2026-10-05)
- **Symptom.** Dense flat stripes in the channel (common-offset) domain, inside a
  V bounded by the line-end truncation arcs. They were strongest at channels 1–30
  and also present around channel 60.
  - At 35–48 Hz, 88% of the prediction's energy at channel 1 was identical
    across shots, against 30% in the reference `mult`.
  - The prediction overshot the reference 1.2–3× at 30–50 Hz on channels 1–30.
- **Cause.** The surface is sampled at Δx = 25 m. Near-horizontal energy
  (apparent velocity → 1500 m/s) is spatially aliased above c/(2Δx) = 30 Hz.
  - Its true |k_x| ∈ (π/Δx, k] folds to [2π/Δx − k, π/Δx), inside the
    propagating band, where A treats it as genuine steep energy.
  - In a laterally near-invariant model (flat seafloor), contributions from inner
    points far from the source then add coherently into flat events.
  - The V boundary is the arrival time of the contribution from the farthest
    inner point, which is limited by the line end.
- **Ruled out by experiment** (no change in the stripes):
  - Residual direct wave. The data need scale 0.950 × 0.5e6 × shotwat, which
    takes removal from −25.5 dB to −44.9 dB.
  - Grazing amplification by the k_x operator (the vertical operator gives the
    same stripes).
  - Near-offset reconstruction (the reconstructed traces behave like the
    measured ones next to them).
- **Fix.** `operator.antialias` multiplies A by a mask that keeps
  |k_x| < min(k, 2π/Δx − k), with a cosine roll-off of 0.1·π/Δx.
  - Below 30 Hz it is inactive.
  - Above, it limits inner angles to sinθ < c/(fΔx) − 1: 30° at 40 Hz,
    14° at 48 Hz.
  - Tested: a horizontally travelling wave at 40 Hz on a 25 m grid is reduced to
    0.7%; a near-vertical one changes by 5e-6.
- **Offset blend.** Far-offset multiples need steep inner angles. At 2.9 km the
  water-bottom multiple's legs are at about 58°.
  - So `antialias_offsets: [h1, h2]` blends the masked prediction (|x_r − x_s| ≤ h1)
    into the unmasked one (≥ h2) with a cosine.
  - The blend is applied to the predicted data matrix, so it works in iterative
    SRME too (tested algebra).
- **Measured on the 240-shot run** (centre shots, misfit after a per-channel LS
  scale; 30–50 Hz unless stated):

  | | ch 1 | ch 10 | ch 30 | ch 60 | ch 90 | ch 110 | total, all freqs |
  |---|---|---|---|---|---|---|---|
  | no mask | 2.97 | 2.75 | 1.85 | 0.68 | 0.33 | 0.38 | 0.406 |
  | mask everywhere | 0.36 | 0.35 | 0.30 | 0.67 | 0.67–1.02 | 0.59–0.97 | — |
  | blend 1000–2000 m | 0.36 | 0.35 | 0.30 | 0.56 | 0.32 | 0.43 | 0.331 |
  | blend 1200–2400 m | 0.36 | 0.35 | 0.30 | 0.48 | 0.32 | 0.43 | 0.330 |

  Prediction fidelity corr(pred, mult) went from 0.839 to 0.863.
- **Choice of h1, h2.** The project configs use [1200, 2400]. These were chosen
  by comparing against the reference `mult`, which is legitimate for this
  synthetic study and should be stated as such. Without a reference, choose them
  from the geometry (output offset beyond which the shallowest multiples' legs
  exceed the alias-free angle).
- **Limits.**
  - The mask cannot recover what 25 m sampling cannot represent. Channel 60 at
    40–50 Hz is still under-predicted (energy ratio 0.48).
  - The real cure is a finer surface grid (interpolated or re-modelled shots at
    12.5 m).
  - On the analytic image-method layer the effect is weak: it has no refracted,
    head or direct waves, i.e. little strong near-horizontal energy.
- **Effect after adaptive subtraction.** Unchanged on this run (centre residual
  0.400 → 0.401). There the final result is limited by primary damage in the
  adaptive step: E(demult)/E(gh) = 0.77–0.85 at 1.1–2.5 s in the centre.

### Regridding to 12.5 m (step `regrid`, with `datamatrix.input: regrid`)
- **Why.** The anti-alias mask suppresses the aliased energy, but it also removes
  real steep energy above 30 Hz; channel 60 at 40–50 Hz stayed under-predicted.
  On a 12.5 m grid the surface sum is alias-free up to c/(2·12.5) = 60 Hz, so
  no mask is needed.
- **Grid.** Fine shots and receivers every 12.5 m: 2·nshot − 1 shots and
  2·nfull − 1 offsets. Fine CMP index μ = 2i + cable_side·o.
  - Existing CMPs (μ even) have offsets every 50 m. The other half (every 25 m)
    is interpolated along offset.
  - New CMPs (μ odd, half-way between existing ones) are the average of the two
    neighbouring CMPs' predictions at the odd offsets. That is linear
    interpolation along common-offset sections over ±6.25 m, where the data are
    smooth (geological dip only).
  - Measured and near-offset-reconstructed traces are never modified (tested
    bit-exact).
- **Offset interpolation (hybrid).** Both parts use sparse IRLS weights shared
  over frequency, so the unaliased low frequencies select the slopes used at the
  aliased high ones.
  - Near offsets (≤ 800 m): NMO at 1500 m/s, then parabolic Radon in 700 m
    windows (q range scaled with offset²).
  - Far offsets (≥ 1200 m): no NMO, linear Radon in 0.3 s × 500 m windows,
    |p| ≤ 7e-4 s/m.
  - A cosine blend in between.
  - **Why not NMO everywhere:** NMO at 1500 m/s cannot represent events arriving
    before h/1500, such as head waves overtaking the direct wave beyond about
    2 km here. Parabolic-with-NMO far-offset errors were 30–53%.
- **Accuracy on synthetics** (relative error at 5–30 / 30–45 / 45–60 Hz):

  | case | 5–30 Hz | 30–45 Hz | 45–60 Hz |
  |---|---|---|---|
  | CMP 50 → 25 m, < 1 km | 0.4–4% | 1–5% | 2–6% |
  | CMP 50 → 25 m, > 1 km (with head wave) | 9% | 9% | 21% |
  | 1D survey, offset-interpolated traces | 1.0–1.2% | 1.6–1.9% | 2.5–5.6% |
  | 1D survey, midpoint-averaged traces | 0.4% | 0.9% | 1.6% |

- **Built-in checks** (`regrid_qc.json`). On every 25th CMP the
  stage re-predicts every other measured trace (100 m gaps), and predicts the CMP
  from its neighbours 12.5 m away. Both are harder than the real job, so they are
  upper bounds on the real-data error.
- **Prediction.** It runs on the fine matrix (Δx = 12.5 m, k_x operator exact),
  and only the original 25 m entries are extracted for `pred`/`prediction.su`.
  On the analytic layer, corr(pred, mult) = 0.9531 against 0.9525 at 25 m; that
  synthetic has little aliased energy.
- **Cost** for 400 shots, single thread (the gathers are independent;
  `regrid.workers` runs them in parallel):
  - interpolation: ~2.8 s per full-size CMP × ~920 CMPs ≈ 45 min;
  - fine data matrix: 423 × 1037 × 799 complex64 ≈ 2.8 GB on disk;
  - one-pass prediction: about 8× the 25 m cost, ~7–10 min;
  - `pre_fine.npy`: ~0.7 GB.
- **Not supported yet.** Iterative SRME on the fine grid would need ~11 GB of
  RAM; it is refused at config validation.

### MCGs and the midpoint aperture (240-shot files, 2026-10-06)
**MCG output.** `predict.mcg` writes, for selected output traces, the contributions
p(x_r, x_k) ∗ a ∗ p(x_k, x_s) over the surface positions x_k. Their stack equals the
predicted trace; the measured difference is < 4e-7, and the identity is tested for
the vertical, k_x, blend and edge-taper operators.

What the MCGs of fldr 120 show (channels 1, 10, 60 and 110):
- the multiples have their apex at x_k ≈ midpoint, at the right times (stationary
  zone correct);
- the live aperture is ±2.9 km for channel 1 and about ±1.5 km for channel 110;
- on the 25 m grid the steep flanks show a checkerboard (spatial aliasing) beyond
  about 1–1.5 km from the apex; on 12.5 m they are smooth.

**Aperture.** `predict.aperture` has weight 1 for |x_k − x_m| ≤ half_width − taper,
with a cosine roll-off to 0 at half_width. It is not separable, so only the
acquisition output traces are evaluated, over the aperture window of each.
- A full-width aperture equals the matrix product, and a finite one equals the
  weighted MCG sum (tested).
- Cost: about 40 s for 240 shots on 12.5 m, against 23 s for the matrix product.

**Results.**

*12.5 m grid* (centre region; residual multiples with the shot-domain / offset-domain
adapt passes):

| half-width | pred. fidelity | shot adapt | offset adapt |
|---|---|---|---|
| full | 0.947 | 0.398 | 0.248 |
| 2000 m | 0.947 | 0.398 | 0.247 |
| 1500 m | 0.947 | 0.398 | 0.248 |
| 1000 m | 0.924 | 0.440 | 0.308 |
| 750 m | 0.935 | 0.454 | 0.343 |

With aliasing removed, the far flanks cancel. Below 1500 m the late multiples lose
their stationary zones (2.5–3.5 s: 0.39 → 0.52–0.59).

*25 m grid*, prediction misfit to `mult` at 30–40 / 40–50 Hz, centre shots:

| channel (offset) | mask [1200, 2400] | aperture 1500, no mask | mask [400, 1000] + aperture 1500 | 12.5 m regrid |
|---|---|---|---|---|
| 1 (150 m) | 0.35 / 0.37 | 1.36 / 3.66 | 0.34 / 0.36 | 0.35 / 0.46 |
| 20 (625 m) | 0.26 / 0.38 | 0.86 / 2.32 | 0.38 / 0.88 | 0.24 / 0.43 |
| 30 (875 m) | 0.27 / 0.52 | 0.52 / 1.91 | 0.49 / 1.74 | 0.26 / 0.45 |
| 45 (1250 m) | 0.36 / 0.78 | 0.33 / 0.91 | 0.33 / 0.91 | 0.31 / 0.27 |
| 60 (1625 m) | 0.42 / 0.71 | 0.20 / 0.26 | 0.20 / 0.26 | 0.20 / 0.19 |
| 110 (2875 m) | 0.32 / 0.38 | 0.32 / 0.38 | 0.32 / 0.38 | 0.32 / 0.40 |

- The aperture removes the aliased far-flank contributions that hurt mid offsets.
  The near-offset aliasing comes from within ±1.5 km, which only the mask (or
  regrid) removes.
- No 25 m combination fixes 500–1300 m output offsets; regridding is the only
  configuration that is good at every offset.
- After the offset-domain adapt, the centre residual is 0.248–0.253 for all of them.
  Adapt absorbs the remaining differences, but the prediction itself is best on
  12.5 m.

### Second pass (`predict.left`), 240-shot test (2026-10-06)
**Setup.** The first pass's multiple-attenuated data (`adapt@offset` → `data.npy`) is
run through nearoffset, regrid and datamatrix again, and used as the left factor:
M = P0·A·P. With an exact P0 this gives the exact multiples. Tested: the analytic layer
goes from corr 0.953 / scale 0.79 to 0.991 / 0.99.

**On the 240-shot files** (centre region):

| measure | one-pass | second pass |
|---|---|---|
| pred / mult in the 2nd-order zone (1.75–1.95 s) | 1.41 | 0.92–0.95 |
| pred / mult, all windows | — | within 0.92–1.00 |
| prediction fidelity | 0.947 | 0.908 |

Errors in P0 (about 25% residual multiples, primary damage) go into the left factor.

After the offset-domain adapt:

| measure | one-pass | second pass | joint regressors [pred, predict@p2] |
|---|---|---|---|
| residual multiples | 0.248 | 0.294 | 0.302 |
| 1.8–2.5 s window | 0.177 | 0.272 | — |
| 2.5–3.5 s window | 0.389 | 0.387 | — |
| peg-legs ch1 | 0.259 | 0.225 | — |
| primaries ch1 | 0.727 | 0.642 | — |
| E demult / E gh | 0.885 | 0.901 | 0.837 |

**Decision:** not adopted, since it is worse overall. The option remains available
for when the first pass is cleaner.

### Real-data options: ghosts off and the 2.5D correction (2026-10-07)
**`operator.ghosts: false`**, for data deghosted in processing.
- A = −Δx·2ik_z / S: no ghost factors. The direct-wave calibration then uses no image.
- With ghosts, S·g_s·g_r is real and negative for a zero-phase wavelet, so the scalar
  operator is +Δx·2ik·a0. Without ghosts the sign flips (−Δx·2ik·a0).
- Tested as the per-k_x identity A_dg = A·g_s·g_r.

**`dataset.propagation: 3d` and `predict.correction_25d`**, for point-source data on a
2D line. The prediction (and any MCG) is filtered by (iω)^(−1/2) and scaled by
√(2π·σ·c), with σ = v·t/4; the source calibration uses the 3D direct field.
- Verified on an analytic 3D water layer: see THEORY §8.
- Full chain on a 3D survey: correlation 0.694 → 0.952, with the absolute amplitude
  restored (one-pass scale 0.81, as for 2D data).
- σ = v t/4 is exact for equal legs. For unequal legs or a v(z) earth it is approximate,
  and adapt absorbs the rest.
- Not available with iterative SRME or order 2, which have more than one surface
  bounce per term.

### Prediction
- **One pass:** M = P A P, streamed in frequency blocks from the `P_f` memmap.
- **Iterative (`iterations: n`):** P0 ← P − P0 A P, with P0 starting at P and
  A·P precomputed. After every iteration P0 goes to time, is cut to the record
  length and comes back, so iterates never wrap into the zero padding. Gaps
  stay 0. The output is M = P − P0, plus `p0.npy`.
- **Inner grid:** shot nodes, regular at the shot spacing. Missing shots
  contribute zero and are counted in `operator.json`.

Results on the analytic layer (56 shots, offsets 150–1025 m reconstructed down
to 0 m, central shots, t > 1.1 s):

| Mode | Correlation with true multiples | LS amplitude |
|---|---|---|
| One pass, kx | 0.953 | 0.79 (higher orders overpredicted) |
| One pass, vertical | 0.950 | — |
| One pass, scalar | 0.92 | — |
| Iterative, 3 iterations | 0.996 | 0.99–1.02 |

### Diagnostics
`prediction_qc.json → fit_to_mult`: the per-frequency complex LS scalar a(f) of
the reference `mult` against the prediction (t ≥ 1.1 s with an 80 ms taper),
coherence, and the time-domain correlation and scalar.
- |a| roughly flat and phase ≈ 0° means the operator is right.
- A phase slope indicates a time shift.
- Phase ≈ ±90° indicates a missing or extra iω.
- Phase ≈ 180° indicates a sign error.

The reference is used for this diagnostic only; nothing in the flow is fitted to it.

### Cable-end truncation and `datamatrix.offset_taper` (400-shot run, 2026-10-07)
- **Symptom.** Events at about 3.0–3.4 s on channels 60–114 of the prediction with
  the opposite dip to the multiples (e.g. shot 156: 3.45 s at 1600 m → 3.15 s at
  2500 m), plus faint arcs at far offsets. They are not in `mult`.
- **Cause.** The left factor P(x_r, x_k) exists only for |x_k − x_r| ≤ 2975 m, so the
  surface sum stops abruptly there (THEORY §7). The MCG of fldr 156 channel 61 has
  strong contributions up to the cut (x_k − x_m ≈ +2150 m) and no cancellation
  beyond it. The end-point term follows the cable-end traveltime. For mid/far
  channels the stationary zone is near the cut, hence channels 60–114.
- **Fix.** A cosine taper of P over the last `offset_taper` metres before the maximum
  offset (both sides of the shot), applied in the datamatrix step.

  Prediction vs `mult`, centre shots 60–340, channels 60–114, 2.8–3.5 s
  (misfit after the best LS scalar):

  | offset_taper | corr | misfit / mult | reverse-dip misfit energy |
  |---|---|---|---|
  | 0 | 0.910 | 0.416 | 0.549 |
  | 400 m | 0.909 | 0.417 | 0.277 |
  | 800 m | 0.884 | 0.468 | 0.344 |

  Final demult (recommended adapt passes, order-2 also from the tapered data matrix),
  same zone, energies relative to `mult`:

  | offset_taper | residual mult. | reverse-dip residual | normal-dip residual |
  |---|---|---|---|
  | 0 | 0.321 | 0.0112 | 0.0916 |
  | 400 m | 0.316 | 0.0040 | 0.0960 |

  QC regions are unchanged (centre 0.171 → 0.170, edges equal). **Recommended:
  400 m.** It reduces the artifact but does not remove it; only longer offsets
  (extrapolation) or a midpoint aperture remove the end point completely.

### Line-start truncation and the line extension (400-shot run, 2026-10-07)
- **Symptom.** A half-diffraction on the near channels of the first ~100 shots,
  from 1.2 s at shot 1 to ~2.3 s at shot 60 (channel 1), in the prediction and,
  after subtraction, in the demult. Not in `mult`.
- **Cause.** The cable trails behind the source (`cable_side: -1`), so the
  stationary bounce points of the first shots lie partly before the first shot,
  where the sum has no terms. The end point x_k = 4000 m (first shot) leaves a term with
  traveltime t_WB(x_r, x0) + t_WB(x0, x_s); that curve lies exactly on the tail
  (THEORY §7). The multiples of these shots are also under-predicted (left-edge
  residual 0.813 against 0.17 in the centre).
- **`predict.edge_taper` does not help.** On the near channels of shots 1–20 the residual on the tail
  goes 0.670 → 0.775 (200 m) → 0.873 (500 m), and the left edge 0.813 → 0.843 → 0.882.
  The taper removes the real contributions the edge shots need, as on the flat layer.
- **Line extension (`datamatrix.extend_left`, `extend_method: replicate`).** Virtual
  shot columns at the shot step before the first shot, which reuse the first
  gather's traces (also through reciprocity). The grid is widened to hold them, and
  receivers that fall off the grid are dropped. Only acquisition shots are output.

  Full chain (recommended adapt passes, order 2 from the same extended matrix):

  | | all | centre | left edge | right edge | peg-legs ch1 | shots 1–20, ch 1–20, on the tail |
  |---|---|---|---|---|---|---|
  | no extension | 0.353 | 0.170 | 0.813 | 0.166 | 0.224 | 0.670 |
  | extend_left 3000 m | 0.183 | 0.161 | 0.274 | 0.166 | 0.214 | 0.285 |
  | + extend_taper 1000 m | 0.183 | 0.161 | 0.273 | 0.166 | 0.214 | 0.285 |

  The taper makes no difference: with 3 km the new end point arrives late or
  outside the record. The right end needs no extension (cable side: the bounce
  points of the last shots are inside the line). Cost: prediction 48 → 104 s,
  order 2 115 → 220 s, P_f 2.7 → 3.5 GB.
- **Validity.** `replicate` assumes the earth near the line end is laterally invariant.
  On Marmousi-II the seafloor is flat and the shallow layers near x = 4 km gently
  dipping, so it works. With a dipping seafloor or strong lateral changes the copied
  shots predict multiples at wrong times. It is therefore off by default and enabled only in
  the Marmousi recommended config. On other data compare the left-edge QC with and without
  it before adopting it.
- **Test.** On the analytic flat layer (exact for `replicate`), the edge shots
  improve by more than 0.05 in correlation and the centre is unchanged
  (`tests/test_predict.py::test_line_extension_on_analytic_layer`).

### Cost (400 shots, single thread)

| Mode | Time | Peak RAM |
|---|---|---|
| One pass | about 0.11 s/frequency × 423 ≈ 1 min, plus reading P_f (0.7 GB) | about 0.7 GB |
| Iterative | about 1–1.5 min per iteration | about 3 GB (P, A·P, P0 and the update in complex64) |

## Stage 4 — adapt

### L2 matching
- **Filter.** Each window gets one non-causal filter f[l], l = −L…L (60 ms, 17 taps
  at 4 ms), shared by all traces of the window.
- **Windows.** Defaults: 0.5 s × 32 traces of a shot gather, 50% overlap in both
  directions.
- **Objective.** f minimises Σ w²(d − f∗m)² + λ‖f‖², where:
  - d is the data with the direct wave removed (`pre`, recorded channels);
  - m is the prediction;
  - w is a Hann bump over the window, used only to weight the estimation.
- **Damping:** λ = damping·mean diag(R_W) + damping_floor·⟨mean diag(R)⟩_gather,
  with defaults 1e-3 and 1e-3.
  - The **floor** is essential. With purely relative damping the filter is
    scale-invariant. Where the prediction is only numerical tails but the data
    contain primaries (e.g. above the first multiple), it amplifies those tails
    to fit the primaries. A test case showed 24% primary damage without the
    floor and 0.0% with it.
- **Blending.** Results are blended with normalised Hann tapers, which form an
  exact partition of unity, edges included. Identity filters reproduce the
  prediction exactly, and one filter shared by all windows equals global
  convolution (both tested).
- **Output.** demult = fs − matched, so the direct wave is kept and the result is
  comparable with `gh`.

### Primary leakage (tests/test_adapt.py)
Primary damage is defined as rms(matched(p + m) − matched(m)) / rms(p): the part of
the matched prediction that exists only because primaries were in the window.

The prediction is the true multiples distorted by a phase filter, a 0.6 gain and an
8 ms shift. Damage < 15% is the stated threshold for the crossing case.

| Case | Primary damage | Multiples left without primaries |
|---|---|---|
| Primaries ≥ one window away from all multiples | 0.0% | 4% |
| Primaries crossing the multiples in the same windows, separable only by moveout | 12% with 32-trace windows; 26% with 16 | 4% |

The crossing case is the expected L2 weakness, and the channel-1 peg-legs at
3.24–3.37 s are of this type. The mitigations are wider windows (more equations
per coefficient: 32 traces × 125 samples ≫ 17 taps), shorter filters, or the L1
variant (Guitton & Verschuur 2004). L1 is implemented; see below for when it helps.

On the analytic layer, one-pass prediction plus adapt leaves 9.2% of the multiple
energy after 1.1 s (central shots).

### L1 option (`adapt.chain[i].params.method: l1`, step `l2_local`)
- **Method.** Hybrid L1/L2, minimising Σ w²·√(r² + ε²) + λ‖f‖², by IRLS
  (Guitton & Verschuur 2004).
  - It starts from the L2 filter, then runs 10 reweighted solves with
    v = 1/√(r² + ε²), where ε = `l1_eps` × rms of the window data (default 0.03).
  - The weights are normalised to a weighted mean of 1, so the L2 damping (with
    its floor) keeps its meaning.
- **Solver check.** With 5% sparse outliers at 20× rms in the data, L1 recovers a
  known filter with 0.2% error, where L2 has 65% error (tested). An exact model
  is recovered to 1e-4.
- **Measured on the seismic synthetics.** "Leak" is the primary damage, "left" the
  multiples left with primaries absent, "total" the residual relative to mult.

  | case | L2 | L1, ε 0.01 | L1, ε 0.03 (default) | L1, ε 0.1 |
  |---|---|---|---|---|
  | crossing primaries ×1 (leak / left / total) | 0.123 / 0.042 / 0.113 | 0.184 / 0.179 / 0.143 | 0.158 / 0.111 / 0.121 | 0.131 / 0.062 / 0.116 |
  | crossing primaries ×6 (total residual) | 0.636 | 0.575 | 0.604 | 0.620 |
  | analytic layer, one pass, centre, t > 1.1 s | 0.092 | — | 0.182 | — |

- **Interpretation.** L1 helps when the residual is dominated by a few strong,
  localised samples (strong primaries relative to the multiples). It does not
  help when primaries and multiples are comparable and dense in the window. It
  is also worse at removing multiples when there is little else in the window:
  L1 prefers to fit most samples exactly and leave a few large residuals. So L2
  stays the default, and L1 is offered for the strong-primary zones of the real
  data, decided on the central160 run.
- **Cost.** About 2.4 s per gather (10× L2), about 16 min for 400 shots.

### Zones, caps and subtraction weight (240-shot test, 2026-10-06)
All variants start from the same 12.5 m prediction; the reference is the
offset-domain pass. Centre region:

| variant | residual | 1.1–1.8 / 1.8–2.5 / 2.5–3.5 s | E demult/gh | primaries ch1 |
|---|---|---|---|---|
| offset (reference) | 0.248 | 0.101 / 0.177 / 0.389 | 0.885 | 0.727 |
| + max_gain 1.0 / 1.2 / 1.5 | 0.206 / 0.207 / 0.214 | 0.086–0.095 / 0.149–0.156 / 0.316–0.332 | 0.897–0.905 | 0.60–0.64 |
| + max_energy_ratio 0.9 | 0.257 | 0.122 / 0.197 / 0.389 | 0.889 | 0.727 |
| subtract_scale 0.9 | 0.253 | 0.134 / 0.195 / 0.377 | 0.895 | 0.683 |
| zoned early (t < 2.6 s) / late (t > 2.4 s, 96 shots, 40 ms) | 0.217 | 0.101 / 0.170 / 0.325 | 0.907 | 0.745 |
| **zoned + max_gain 1.2 (recommended)** | **0.198** | 0.086 / 0.147 / 0.306 | **0.914** | **0.571** |

**Why the gain cap helps.** The deterministic prediction already has the right
amplitude (global scale 0.95). The cap therefore only removes filters that amplify
the prediction to fit primaries. It was active in 25% of the windows, and the result
is insensitive between 1.0 and 1.5.

### Order-2 regressor (`predict.order: 2`), 240-shot test (2026-10-06)
**What it is.** M₂ = P·A·P·A·P (computed as (P·A·P)·A·P per frequency block), used as
a second adapt regressor next to the order-1 prediction, so the orders get separate
filters. The one-pass prediction over-predicts order k by a factor of k.

**Results.** On the analytic layer it gives a small gain (residual 0.092 → 0.086). On
the 240-shot files, with the recommended zoned passes and `max_gain: 1.2` (centre):

| variant | residual | E demult/gh (late window) | peg-legs ch1 | primaries ch1 |
|---|---|---|---|---|
| recommended (order 1 only) | 0.198 | 0.914 (0.924) | 0.254 | 0.571 |
| + order 2 in both passes | 0.211 | 0.884 (0.895) | 0.200 | 0.627 |
| + order 2 in the late pass only | 0.199 | 0.895 (0.896) | 0.200 | 0.627 |

**Interpretation.**
- Order 2 improves the peg-legs (0.254 → 0.200) but removes more primary energy.
  `max_gain` caps only the first regressor, so the extra filter is unconstrained.
- **Not adopted as the default.** For processing aimed at the peg-legs, the late-pass
  variant gives the same overall residual with better peg-legs, at the cost of about
  3% more primary energy removed after 2.5 s.

### Order-2 wrap-around fix (400-shot run, 2026-10-06)
**Problem.** The order-2 term multiplies three records (up to 3 × 3.5 s), but the data
matrix is padded only to 2 × ns (period 7.2 s). The excess wrapped onto 0–3.5 s: the
order-2 prediction had as much energy before 1 s (where nothing exists) as in its real
multiples. The order-1 prediction (a two-record product) was clean, below 1e-6.

**Fix.** The first product P·A·P is cut to the record length in time (through a
temporary on-disk array) before the second product. Everything is causal, so the output
is exact for t < ns. Early rms went from 8.6e-4 to 3.9e-7, and the real multiples are
unchanged. A test against explicit time-domain triple convolution checks this.

**Effect on the result.** Unchanged (centre 0.171, peg-legs 0.223). The order-2
regressor is used only after 2.4 s, where the wrapped energy was negligible.

### Constraining the extra regressor (240-shot test, 2026-10-06)
**Correction to the order-2 analysis above.** `max_gain` (`gain_mode: total`) already
caps the *total* matched output relative to the first regressor. The extra primary
damage comes from the shape freedom of the second filter, not from its amplitude.

**Two new options:**
- `gain_mode: each` caps every regressor's contribution against its own amplitude;
- `extra_damping` multiplies the damping of every regressor after the first.

**Results.** Late pass with [pred, predict@ord2]; centre region:

| late-pass setting | residual | 2.5–3.5 s | E demult/gh | peg-legs ch1 | primaries ch1 |
|---|---|---|---|---|---|
| (recommended, no order 2) | 0.198 | 0.306 | 0.914 | 0.254 | 0.571 |
| order 2 | 0.199 | 0.306 | 0.895 | 0.200 | 0.627 |
| order 2, each | 0.213 | 0.337 | 0.910 | 0.200 | 0.583 |
| order 2, extra_damping 10 | 0.192 | 0.291 | 0.898 | 0.199 | 0.622 |
| **order 2, extra_damping 100** | **0.186** | **0.278** | 0.904 | 0.204 | 0.599 |
| order 2, each + extra_damping 10 | 0.185 | 0.274 | 0.902 | 0.199 | 0.587 |
| order 2, each + extra_damping 100 | 0.185 | 0.275 | 0.905 | 0.204 | 0.596 |
| order 2, extra_damping 1000 | 0.192 | 0.292 | 0.911 | 0.236 | 0.573 |

**Interpretation.** Strongly damping the order-2 filter lets it make only the
correction the data clearly need.
- Gains: residual 0.198 → 0.186 (−6%), the late window −9%, peg-legs −20%.
- Cost: about 1% of the primary energy (0.914 → 0.904), concentrated after 2.5 s.

### Chain of adaptive steps (2026-10-07)
The former passes became one step type (`l2_local`) of a chain of interchangeable
steps sharing one contract: a pure function of (D, M, gather geometry, params) returning
the matched multiples and diagnostics; P_est = D − matched is computed by the runner
wrapper, which also applies the shared `zone`, `band` and `protect` options. Sorting
into shot / common-offset / common-receiver gathers is the runner's job (index pairs
per gather, exact round trip).
- **Port.** `l2_local` reproduces the former pass engine bitwise on the layer survey
  for four configurations: the recommended zoned common-offset passes with two
  predictions and gain caps, a residual cascade, `previous:hilbert`, and L1 with
  `gain_mode: each` and an offset zone (`tests/test_adapt_chain.py`, reference frozen
  in `tests/_legacy_adapt.py`). Zone semantics: a zoned first `data` pass kept nothing
  outside its zone, hence `zone.outside: zero` for it; later `data` passes kept the
  previous result (`outside: model`, the default).
- **Transforms** (NumPy, no new dependency):
  - an analytic log-Gabor tight frame along time (THEORY.md section 11);
  - a curvelet-like wedge frame in (kx, f), real or complex: tight (sum of squared
    windows = 1), reconstruction error ~1e-15, redundant (49 wedges for 5 scales / 8
    angles), not the decimated FDCT.
- **Synthetic checks** (48 traces × 400 samples, crossing hyperbolic primaries and
  multiples):
- **`wavelet_unary_wiener`** (rewritten 2026-10-07 after THEORY.md section 11). Results
  below are synthetic; on the 400-shot line it did not improve the recommended chain
  (next section).
  Tests are in `tests/test_wavelet_wiener.py`.
  - Frame: tight. Reconstruction, Parseval and dot-product checks hold to about
    1e-15; in-band ripple is 0.02 %. Band-scale wrap-around at the trace ends is below
    1e-5. The residual bands have 1/t tails, so they are not adapted by default.
  - Constant scale 0.7: recovered exactly, multiples fully removed.
  - Gain rising from 0.6 to 1.4 over 0–60 Hz, plus a 30° rotation: per-scale gains
    within 2 % of the energy-weighted target, phase 30.0 ± 0.1°, residual 0.008. A
    20 ms L2 filter leaves 0.053.
  - Uncorrelated random primaries at half the multiple energy, measured as primary
    leakage: 0.175 with the default 3 periods × 9 traces, 0.131 with 5 × 15, 0.242
    with 2 × 5. `l2_local` (16 traces × 0.5 s) gives 0.130. Wider windows mean less
    leakage. With the defaults this step leaks more than `l2_local`; that trade-off
    pays for its very local amplitude and phase correction.
  - A 12 ms delay: residual 0.042 without the lag search and 0.002 with
    `max_lag: 0.016`; the recovered lag is 12 ms. The lag search adds freedom and
    raises leakage a little (0.197 against 0.175).
  - Layer survey:
    - alone: residual 0.051 (`l2_local` alone: 0.092);
    - after `l2_global`: 0.359 → 0.056;
    - after `l2_global` + `l2_local` (QC test): 0.110 → 0.045.

    Primary damage cannot be judged on this fixture, because almost nothing of `gh`
    survives the QC mute.
- **Curvelet steps** (synthetic results; on the 400-shot line they did not improve the
  recommended chain, next section) (rewritten 2026-10-07 after THEORY.md section 12; tests in
  `tests/test_curvelet.py`; 64 traces × 512 samples, 22 Hz linear events).
  - **Scale-only error.** The first synthetic (prediction 1.1× and 4 ms late) is
    exactly a convolution, which favours L2: `l2_local` 0.017 primary error,
    curvelet threshold 0.10. On the older hyperbolic case (1.1× only): threshold 0.076,
    bayesian 0.060, `curvelet_match` 0.027, `l2_local` 0.056; the first, simpler
    implementation gave 0.035 there.
  - **Directional case**, the fair test: primaries at +4 ms/trace; two multiple
    families at −3 and +1 ms/trace with opposite prediction errors (1.15× / 4 ms late
    and 0.85× / 4 ms early), all crossing at the same times. Primary error:

    | step | primary error |
    |---|---|
    | `l2_local` | 0.719 |
    | `l2_global` | 0.803 |
    | wavelet | 0.467 |
    | curvelet threshold (soft) | 0.243 |
    | curvelet threshold (hard, λ 1.5) | 0.171 |
    | bayesian (defaults) | 0.268 |
    | `curvelet_match` | 0.231 |

  - **Per-dip gains** (`curvelet_match`, data multiples 0.8× and 1.3× by dip): 0.803 /
    1.294 recovered, multiple error 0.049. `l2_local` gives 0.215 and the wavelet step
    0.103.
  - **What did not work:**
    - leaving the coarsest scale out, and only 4 scales: half the error came from
      there;
    - `curvelet_match` with 3-wavelength gains and no angle pooling: it fits the
      primaries too (0.415);
    - hard threshold at λ = 1 (rounding decides);
    - the bayesian mode with μ = 1 or λ = 1 (0.36–0.59).

    Soft thresholding has a floor of about 9 % where events cross, even with a
    perfect prediction (2.9 % without crossings).
  - **Layer survey chains:**
    - `l2_global` → wavelet → `curvelet_separation`: 0.359 → 0.056 → 0.012;
    - `l2_global` → `curvelet_match`: 0.359 → 0.100.

    Primary damage cannot be judged there (gh is almost entirely muted).
- **Restart.** `--from-step K` reuses steps 0..K−1 only when their chained
  specification hash (inputs' output hashes, `init`, resolved step specs) is unchanged;
  the result is bitwise equal to a full run.

### Chain steps on the 400-shot line (`recommended`, 2026-10-08)
**Summary:** on Marmousi-II, none of the new steps improves on the recommended L2
chain at any setting tried. The refactor itself is exact. Read the synthetic results
above with this in mind.

**Regression at full size.** `srme adapt --config configs/recommended.yaml --variant
chainref` (two zoned `l2_local` steps, the migrated recommended passes) reproduces the
`adapt` stage written by the former pass engine bitwise: `matched`, `demult`, `data`,
and both intermediate steps. Cost: 2 min 40 s single-threaded (early step 29 s, late
step 125 s), 1.4 GB. The stage is kept as a starting point (`adapt.init`).

**Subset test.** The steps were called directly on stage arrays (read-only, no stage
written), starting from the recommended chain's `matched`, which is what a further
chain step receives. Metrics and mute are those of the `qc` stage: residual
rms(demult − gh)/rms(mult), corr with gh, E(demult)/E(gh), demult = fs − matched.
- **Identity check:** forcing the gains to 1 (`gain_clip: [0.9999, 1.0001]`,
  `max_phase: 0.01`) reproduces the baseline to four digits for
  `wavelet_unary_wiener` and `curvelet_match`, so the subset test itself is sound.
- **Common-offset sections:** channels 2, 31, 61 and 101, 400 shots each; metrics on
  centre shots 60–339.

  | step after the recommended chain | residual | corr gh | E/gh |
  |---|---|---|---|
  | none (baseline) | **0.220** | 0.984 | **0.905** |
  | `wavelet_unary_wiener`, defaults | 0.626 | 0.890 | 0.422 |
  | wavelet, 5 periods × 31 traces, `gain_clip` [0.8, 1.2] | 0.253 | 0.981 | 0.828 |
  | `curvelet_separation`, soft, λ 1 | 0.306 | 0.972 | 0.768 |
  | `curvelet_separation`, hard, λ 1.5 | 0.284 | 0.972 | 0.928 |
  | `curvelet_match`, defaults | 0.311 | 0.969 | 0.803 |
  | `curvelet_match`, 20 wavelengths, ±2 angles, `gain_clip` [0.8, 1.2] | 0.216 | 0.985 | 0.887 |

  The last line lowers the residual by 2 % but loses 2 % of primary energy: no net
  gain.
- **Shot gathers:** shots 150, 200 and 250 (centre), 10 and 390 (edges). Baseline:
  residual 0.144, corr 0.988, E/gh 0.908 at the centre.
  - The wavelet step: 0.533 with defaults, 0.171 with 20 periods × 61 traces and
    `gain_clip` [0.9, 1.1].
  - `curvelet_separation`: 0.26–0.39 over λ 0.7–3 and soft/hard.
  - `curvelet_match`: 0.169–0.27.
  - Bayesian mode (one gather): 0.219, at 46 s per gather.
  - None beats the baseline. Every step lowers E/gh except hard thresholding, which
    keeps the primary energy but leaves more multiples.

**Oracle model.** Each step was given the true multiples (`mult`) as the model, where
the answer without any step is exact (residual 0). Residuals:
- shot gathers: wavelet 0.537, curvelet soft 0.280, hard 0.248, `curvelet_match`
  0.263, `l2_local` (20 ms, 32 traces) 0.362;
- common-offset sections: 0.70, 0.31, 0.26, 0.54, and 0.41 for `l2_local` (60 ms,
  64 shots).

The limit is therefore leakage of primaries into the estimate, not the prediction
error. After the QC mute, primaries carry as much energy as the multiples, with
E(gh)/E(mult) at the centre:

| window | E(gh)/E(mult) |
|---|---|
| all | 0.94 |
| 1.1–1.8 s | 0.42 |
| 1.8–2.5 s | 0.64 |
| 2.5–3.5 s | 1.99 |

Inside local windows they correlate with the multiples, so any unconstrained local
estimator fits them. The recommended chain holds this back with wide common-offset
windows, `max_gain: 1.2` and time zones; with the oracle model and no cap,
`l2_local` damages too.

**Why the synthetic wins do not transfer.** The synthetics had primaries at half the
multiple energy or less, separated from the multiples by dip by construction. Marmousi
has neither.

**Cost per gather, measured:**

| step | shot gather (114 traces) | common-offset section (400 traces) |
|---|---|---|
| wavelet | 0.4–0.5 s | 2 s |
| curvelet threshold | 1.2–1.6 s | 5 s |
| `curvelet_match` | 4–6 s | 15–17 s |
| bayesian | 46 s (about 5 h for the line) | — |

**Not tested yet** (see the next section for the over-fitting fixes, 2026-10-08):
- the new steps restricted to times where multiples dominate (1.1–1.8 s, via `zone`);
- a gain cap relative to the model, like `max_gain`, for the wavelet and curvelet
  steps (`gain_clip` caps the coefficient, not the matched-to-model ratio per
  window);
- `common_receiver` gathers.

Until one of these beats the baseline on this subset, the recommended chain stays the
production setting, and full-line runs of the new steps are not worth their cost.

### Over-fitting of the adaptive steps: diagnosis and fixes (2026-10-08)
Data: Marmousi-II, 40 central shots (180–219), shot gathers, read-only on the
`recommended` run. Metrics as in `qc` (same mute): residual = rms(demult − gh)/rms(mult),
E/gh = E(demult)/E(gh). Scripts were run from the session scratchpad and not kept.

**Diagnostics.**
- **Oracle ladder.** Models, from correct to realistic:
  - L0: the true `mult`;
  - L1: `mult` × the vertical ghost pair at 7.5 m and a 20° rotation;
  - L2: `mult` with a 0–6 ms offset-proportional shift and a dip-dependent amplitude
    error;
  - L3: the real prediction.

  With the true model, where the answer is exact, every local step damaged it about
  equally at every level. Old defaults: wavelet 0.503 (E/gh 0.26), curvelet separation
  0.243 (0.67), `curvelet_match` 0.272 (0.73), `l2_local` 0.389 (0.93); `l2_global` 0.111
  (1.00). The limit was leakage of primaries into the estimates, not model error.
- **Kinematics.** The raw and `l2_global` predictions have 0 ms lag against `mult` in
  every window (1.2–3.5 s) and offset band, with correlation 0.89–1.00. No timing error.
- **Aliasing.** At most 0.2 % of the energy is outside the 1500 m/s cone in shot gathers,
  and 1–4 % in common-offset sections, which is leakage from only 40 traces.
- **t² gain.** No effect on the wavelet or curvelet steps (their normalisation is
  local). Mixed for `l2_global`: 0.111 → 0.083 with the true model, 0.336 → 0.360 with
  the real prediction.
- **Scaling audit.**
  - The wavelet floor ε (relative to the model energy) was almost never active, and
    |a| reached 5–27 at the 95th percentile and 7–37 at the 99th.
  - Curvelet thresholding zeroed about 30 % of the coefficients, holding 3–5 % of the
    primary energy per scale.
- **Window size.** With the true model, leakage fell steadily as the windows grew:
  - wavelet: 0.506 → 0.102 from 3 periods × 9 traces to 30 × 113;
  - `curvelet_match`: 0.269 → 0.118 at 40 wavelengths with ±3 angles.

  Too few independent samples per estimated coefficient.
- **The `l2_local` 0.77** with 113-trace × 1 s windows: in the windows at 0–1.0 s and
  0.5–1.5 s the model holds 0.3–0.6 % of the data energy, and least squares amplified it
  13–16× to fit primaries, which leaked below the mute.
- **Invariance.** `l2_local` with one window covering the gather differed from
  `l2_global` by 6.6 %, because of its Hann estimation weights. `taper: none` (new) makes
  them equal.

**Fixes** (THEORY.md section 13):
- an invariance option, `taper: none` / `box`;
- a ridge toward the incoming model, relative to the local data energy (`mu_rel`), with
  a `max_gain` safeguard;
- windows sized by degrees of freedom (`min_dof_ratio`);
- hard thresholding at λ 1.5 as the curvelet default, plus a debiased variant;
- `l1_match`;
- a do-no-harm gate in `qc`.

Defaults were chosen on 10 of the 40 shots, so the ladder below is not fully independent
of that choice:
- wavelet: `mu_rel` 1, `min_dof_ratio` 30;
- `curvelet_match`: `mu_rel` 1;
- `l2_local`: still `mu_rel` 0, which keeps it bitwise identical to the recommended
  config.

**Ladder after the fixes** (residual / E/gh):

| | L0 true | L1 ghost + 20° | L2 shift + dip | L3 real |
|---|---|---|---|---|
| recommended chain (full line, reference) | – | – | – | 0.131 / 0.912 |
| `l2_global` | 0.111 / 1.004 | 0.122 / 1.007 | 0.225 / 1.074 | 0.336 / 1.086 |
| `l2_local` | 0.389 / 0.931 | 0.398 / 0.944 | 0.399 / 0.948 | 0.279 / 0.893 |
| `l1_match` (global) | 0.024 / 0.999 | 0.083 / 1.004 | 0.217 / 1.073 | 0.352 / 1.110 |
| wavelet | 0.048 / 0.967 | 0.311 / 1.130 | 0.480 / 1.300 | 0.262 / 0.966 |
| curvelet separation (hard 1.5) | 0.217 / 0.897 | 0.266 / 0.768 | 0.487 / 1.297 | 0.245 / 0.836 |
| `curvelet_match` | 0.045 / 0.970 | 0.344 / 1.191 | 0.460 / 1.269 | 0.184 / 0.923 |
| `l2_global` → wavelet | 0.094 / 0.970 | 0.105 / 0.973 | 0.171 / 1.012 | 0.265 / 0.980 |
| `l2_global` → `curvelet_match` | 0.085 / 0.969 | 0.098 / 0.973 | 0.154 / 1.005 | 0.209 / 0.946 |
| `l2_global` → wavelet → curvelet sep. | 0.221 / 0.920 | 0.224 / 0.923 | 0.227 / 0.933 | 0.296 / 0.948 |
| `l1_match` → wavelet → curvelet sep. | 0.217 / 0.901 | 0.222 / 0.911 | 0.222 / 0.915 | 0.278 / 0.917 |

**Gate at L0** (threshold E/gh ≥ 0.96, relaxed from 0.97 on 2026-10-08; chain steps
judged against their input, the previous step):
- **Pass:**
  - `l1_match` (median |g| 0.99, 5–95 % 0.97–1.00);
  - wavelet (E/gh 0.967, |g| 0.94–1.02, phase about 0°);
  - `curvelet_match` (0.970, 0.94–1.03);
  - wavelet and `curvelet_match` after `l2_global`: residual 0.111 → 0.094 and 0.085.
- **Fail:**
  - `l2_global`: median |g| 0.915, i.e. an 8–9 % under-subtraction when primaries are
    present;
  - `l2_local`: 5th-percentile gain 0.62, E/gh 0.93;
  - curvelet separation, alone and in every chain (5th-percentile gain 0.65–0.70,
    E/gh 0.90–0.92).

**Conclusions.**
1. **Regularisation trades correction for safety.** The regularised wavelet step and
   `curvelet_match` no longer damage a correct model, but alone they cannot correct
   large model errors (L1, L2: 0.31–0.48). After `l2_global` they improve on it at every
   level with E/gh 0.95–1.01.
2. **Best single step on the real prediction:** `curvelet_match`, 0.184, E/gh 0.92. The
   recommended full-line chain (common-offset windows of 64–96 shots, gain cap, zones)
   still has the lowest residual, 0.131 with E/gh 0.91. Its result has not been compared
   with the new steps run in the same domain.
3. **Curvelet separation harms at every level**, inside chains too. Its hard threshold
   has a leakage floor of 0.217 with the true model.
4. **The debiased variant (least-squares refit of the hard support) is worse:** 0.545,
   E/gh 1.40 with the true model. On a redundant frame the refit drifts back toward D,
   multiples included. It is kept as an option, not recommended.
5. **`l1_match` is the safest filter with a correct model** (it treats primaries as
   outliers), but weak with the real prediction (0.352).

**Cost.** Per 114 × 876 shot gather, single thread with 4 jobs running:
- `l2_global` 0.03 s, `l2_local` 0.2 s, `l1_match` 0.4 s;
- wavelet 1.5 s;
- curvelet separation 2.9 s;
- `curvelet_match` 12 s.

The ladder took 27 min for the four levels in parallel, each process under 770 MB. The
QC gate costs the steps' time on `ngathers` (default 6) gathers per chain step.

### Choosing the chain: hold-out, domains, full line, hybrid (2026-10-08)
Shots, all independent of the 10 used to choose the defaults:
- the ladder on the central 40 (180–219);
- a hold-out set of 40 (0–9 and 390–399 at the line ends, 90–99 and 300–309 interior);
- full-line runs over all 400 shots.

Every chain step is judged against its actual input, the previous step's output. Read
the numbers with the sampling caveat below.

**Reference chain at every ladder level.** The reference estimates in common-offset
sections of 64–96 shots, so it is run on the full line at each level and evaluated on
the same shots. At L3 it reproduces `adapt@chainref` bitwise. With the true model (L0)
it damages the exact answer (residual 0.168, E/gh 0.906 on the central shots; 0.259 /
0.899 hold-out) and fails the gate.

**Domain.** Hold-out shots, final step of `l1_match` → `curvelet_match`, residual / E/gh:

| level | shot gathers | common-offset sections |
|---|---|---|
| L3 (real prediction) | 0.223 / 0.944 | 0.228 / 0.949 |
| L2 (offset-dependent model error) | 0.170 / 1.001 | **0.079** / 0.981 |

Common-offset sections see a nearly constant error along the section and are much more
robust when the prediction error varies with offset. That is the default domain for the
new chains.

**Full line** (centre region, 280 shots). Paired differences against the reference, with
95 % moving-block bootstrap intervals (blocks of 20 shots), `qc.paired`:

| chain | residual | Δ [95 %] | E/gh | Δ [95 %] | peg-legs ch1 | primaries ch1 |
|---|---|---|---|---|---|---|
| reference (`adapt`) | 0.161 | – | 0.902 | – | 0.214 | 0.477 / 0.889 |
| hybrid: reference → `curvelet_match` (offset) | **0.157** | −0.004 [−0.005, −0.003] | 0.894 | −0.008 [−0.010, −0.006] | **0.199** | 0.470 / 0.879 |
| `l1_match` → `curvelet_match` (offset) | 0.181 | +0.020 [+0.010, +0.032] | **0.941** | +0.039 [+0.029, +0.048] | 0.266 | **0.388 / 0.932** |
| `l1_match` → `curvelet_match` (shot) | 0.200 | | 0.919 | | 0.274 | 0.402 / 0.920 |
| `l1_match` → wavelet (offset) | 0.239 | | 0.952 | | 0.300 | 0.401 / 0.931 |

All paired differences are significant.
- **Hybrid:** better than the reference on 92 % of the shots, and best at the
  peg-legs. It does **not** combine the reference's multiple removal with the new
  chain's primary protection: `curvelet_match` cannot put back primaries the reference
  already removed, so the hybrid inherits that damage and adds a little.
- **2D vs 1D at the peg-legs:** `curvelet_match` beats the wavelet step in the same
  domain (0.266 vs 0.300).
- **The reference's peg-leg lead is not a domain effect** (hold-out: 0.237 vs 0.303 shot
  and 0.312 offset). It most likely comes from its order-2 regressor (see the order-2
  sections above).
- **Gate on the full line:** the hybrid's `curvelet_match` and both steps of the new
  chain pass.

**Cost** (full line, single thread):

| run | time | peak memory |
|---|---|---|
| `l1_match` → `curvelet_match` (offset) | 72 min | 1.5 GB |
| same chain in shot gathers | 54 min | 1.5 GB |
| hybrid (`curvelet_match` from the saved reference) | 33 min | 1.6 GB |
| `l1_match` → wavelet (offset / shot) | 15 / 6 min | |

Each run takes 1.4 GB of disk; QC of 3–4 candidates takes 4 min and 3–5 GB.

**Default and rationale.** The production default stays the reference chain
(`configs/recommended.yaml`, unchanged).
- **No chain dominates:** each candidate improves one metric only by giving up the
  other, significantly in both directions. That makes the choice a processing
  objective, not a technical result.
- **The reference sits between the alternatives** and is the documented, validated
  setting.

The alternatives, as `adapt` variants on the same predictions:
- **Most multiple attenuation, especially the peg-legs:** the hybrid, +33 min. Use
  `adapt.init: {stage: adapt@chainref, step: -1}`,
  `adapt.chain: [{step: curvelet_match}]` and `adapt.domain: common_offset`.
- **Primary preservation** (amplitude-sensitive work): `l1_match` → `curvelet_match` in
  common-offset sections. 4 % more primary energy, 12 % more residual; the only chain
  whose steps all pass the do-no-harm gate.

**Sampling-noise caveat.** Rankings on 40-shot subsets were unreliable.
- On the central shots, the reference led clearly (0.131 vs 0.194).
- On the hold-out shots, the new chain led (0.223 vs 0.239).
- On the full line, the reference led again (0.183 vs 0.193 overall), with intervals
  that exclude zero.

Neighbouring shots share their multiples, so 40 shots are fewer independent samples
than they look. Single subsets swung by more than the differences being ranked. Rank
chains on full-line, paired, block-bootstrap differences (`qc.paired`). Block length
(20 shots) is a choice: longer blocks give wider intervals.

**The L0–L3 ceiling argument.** The oracle ladder separates the two error sources:
- **L0 (true model):** the estimator's own damage, its leakage floor.
- **L3 − L0:** what the prediction error adds.

L0 is not a strict lower bound for L3, because errors can compensate: the reference
gives 0.168 at L0 but 0.131 at L3 on the central shots. Still, the gap shows where the
remaining residual comes from:
- **New chains:** L0 is 0.04–0.06 and L3 0.17–0.23, so roughly three quarters of the
  residual comes from the prediction. Better adaptive steps have little left to gain.
- **The reference:** L0 ≈ L3, so it sits at its own estimator floor. More adaptivity of
  the same kind will not help either.

Either way, the next gains must come from prediction quality.

**Residual breakdown and prediction quality** (full line, centre shots, below the mute):
- **Where each chain's residual is:**
  - the reference keeps 45 % of its residual energy at 2000–2975 m (1.8–3.5 s), while
    its near-offset residual relative to the local multiples is high (0.61–0.65 at
    1.8–2.5 s, 150–1000 m);
  - the new chain halves the near- and mid-offset residual, but 47 % of its residual
    energy sits at 2000–2975 m in 1.8–2.5 s (0.169 vs 0.095 for the reference).
- **The raw prediction against `mult`:**
  - near offsets (150–475 m) correlate worst at 1.8–3.5 s (0.92–0.93; 0.36–0.39 left
    after the best scale factor, i.e. shape error), and are 10–16 % too strong;
  - far offsets (2000–2975 m) at 2.5–3.5 s are 1.81× too strong, and mid offsets at
    1.8–2.5 s 1.31× too strong. That is consistent with one-pass over-prediction of
    higher orders and with cable-end truncation.
- **Near-offset reconstruction** (stage `nearoffset`): hold-out error median 18.8 %,
  90th percentile 45 % on this line, against the 12 % quoted for the 240-shot files.
  The hold-out is a harder extrapolation than the real 0–125 m gap, so this overstates
  the true error.

**Next, on prediction quality:**
1. The sensitivity of the near-offset prediction to the reconstruction (perturb or
   replace the 0–125 m traces and re-predict on a subset).
2. Far-offset over-prediction: order 2 as a regressor in the new chains, and the
   `offset_taper` / extension at the cable end.

### Model-error QC on the full line (2026-10-08)
Because fs = gh + mult exactly, P_est − gh = −(M_matched − mult): the subtraction
error is the model error E. Outputs mislead, because aggressive subtraction looks
cleaner even when it removes primaries. `qc.errors` (WORKFLOW.md) therefore maps E.
Metrics per time × offset bin, for every run and its raw prediction:
- error ratio, rms(E)/rms(mult);
- leakage, corr(E, gh) and the projected energy;
- amplitude ratio and LS gain against mult.

The panels share one clip, and the paired block bootstrap is applied. Accumulation
streams one gather at a time: the full-line QC of two runs plus the raw prediction
peaked at 2.2 GB (5.2 GB before) and took 74 s.

**Reference vs `l1_match` → `curvelet_match` (common offset)**, full line. Centre region
(280 shots) for the overall numbers, all 400 shots for the focus cases. Δ is new − reference
with a 95 % block-bootstrap interval; * marks an interval that excludes 0.

| | reference | new chain | raw prediction | Δ new − ref |
|---|---|---|---|---|
| error ratio | 0.161 | 0.181 | 0.435 | +0.020 [+0.010, +0.032] * |
| leakage corr(E, gh) | 0.377 | 0.252 | 0.095 | −0.125 [−0.144, −0.109] * |
| leaked energy / E(mult) | 0.004 | 0.002 | 0.002 | −0.002 * |
| LS gain | 0.977 | 0.943 | 1.171 | −0.034 [−0.037, −0.033] * |
| ch 1, 1.2–3.0 s: error / leaked energy / gain | 0.429 / 0.027 / 0.864 | 0.291 / 0.013 / 0.872 | 0.328 / 0.010 / 1.003 | error −0.138 [−0.181, −0.096] * |
| peg-legs ch 1, 3.2–3.4 s: error / leak corr / gain | 0.214 / 0.081 / 0.948 | 0.266 / 0.081 / 0.915 | 0.379 / 0.039 / 1.065 | error +0.052 *, gain −0.033 * |
| primaries ch 1, 2.6–2.8 s: error / leaked energy | 0.477 / 0.037 | 0.388 / 0.014 | 0.434 / 0.012 | error −0.089 *, leaked −0.022 * |

**Findings.**
1. **The new chain leaks significantly fewer primaries.** Its higher overall error comes
   from amplitude under-matching (gain 0.943 vs 0.977), not from leakage.
2. **Where each run wins** (48 bins, centre; 16 vs 27, the rest without data):
   - the new chain is better in 27 bins, at near and mid offsets in 1.45–2.95 s, where
     the reference under-matches (gain 0.68–0.83) and leaks (corr 0.36–0.47);
   - the reference is better in 16 bins, mostly at the farthest offsets (2.5–3.0 km)
     after 2 s. There the raw prediction is 1.4–1.9× too strong; the reference's 0.5 s ×
     96-shot windows follow that, while the new chain over-corrects (gain 0.71–0.79,
     error 0.27–0.38).
   - Likely cause: `l1_match` (global scope) fits one filter per common-offset section,
     which cannot follow an over-prediction that changes with time, and
     `curvelet_match`'s pull toward the model limits the correction. Testable with
     `l1_match` local scope or time zones.
3. **Channel 1, 1.2–3.0 s:** the reference is worse than the raw prediction (0.429 vs
   0.328). It under-matches (gain 0.86) and leaks twice the primary energy of the new
   chain, which is slightly better than the raw prediction (0.291).
4. **Peg-legs at 3.2–3.4 s, channel 1:** the gap (0.266 vs 0.214) is pure amplitude.
   Leakage is identical and low (0.081); the new chain under-matches more (0.915 vs
   0.948). This is consistent with the reference's order-2 regressor correcting the
   one-pass over-prediction of the higher orders (raw gain 1.065 there).
5. **Some leakage comes from the prediction itself:** at near offsets in 1.15–1.75 s the
   raw prediction's error correlates 0.6–0.7 with gh, with small energy (error ratio
   0.04–0.21). Adaptation then inherits it.

**Implications.** The remaining gap of the new chain is an amplitude problem at far
offsets and late times, plus the peg-legs, not leakage. The next experiments are a
time-local first step (`l1_match` local, or zones) and order 2 as an extra regressor.
Both stay within the do-no-harm gate.

### Prediction amplitude: padding, obliquity, the truncated series, ρ(AP) (2026-10-08/09)
**1. Padding is not the cause of the far-offset over-prediction.** The raw prediction
(padding on: 3 km replicated to the left, no taper) is too strong by the same amount
along the whole line: far offsets (2000–2975 m, t > 2 s) give 1.44 / 1.47 / 1.45 at the
left end / centre / right end. The right end was never padded, and the per-shot ratio
stays between 1.39 and 1.52 from x = 4000 to 14 000 m. With the padding off, the first 20
shots have almost no far-offset prediction (ratio 0.02–0.12): the padding supplies the
contributions whose bounce points lie before the line, and adds no excess. Centre shots
are identical with or without it.

**2. The obliquity hypothesis was tested and rejected.** An over-prediction growing with
offset and time (1.10–1.16 near, 1.31 mid, 1.81 far late) fits 1/cos θ at plausible
angles, but the operator already contains cos θ:
- the dipole factor 2ik_z = 2ik cos θ;
- angle-dependent ghosts sin(k_z d);
- `angles: kx` in the run, with the analytic water-layer test accurate to 2e-3 out to
  2.5 km (THEORY 6).

Adding cos θ would double-count it. The fit was a coincidence of where the multiple
orders fall in time and offset.

**3. The cause is the truncated SRME series.** One pass M1 = PAP over-predicts order-k
multiples k-fold (THEORY 7). Subtracting the second term M2 = PAPAP, which already
exists as `predict@ord2`, with **no adaptive subtraction**:

| error ratio / LS gain | all | left 0–59 | centre 60–339 | right 340–399 | ch1 1.2–3.0 s | ch1 peg-legs | far >2 km, t>2 s |
|---|---|---|---|---|---|---|---|
| M1 (current prediction) | 0.438 / 1.17 | 0.456 / 1.14 | 0.435 / 1.17 | 0.438 / 1.18 | 0.328 / 1.00 | 0.379 / 1.06 | 0.631 / 1.36 |
| **M1 − M2** | **0.118 / 0.99** | **0.194** / 0.97 | **0.098** / 0.99 | **0.103** / 0.99 | **0.238** / 0.96 | 0.231 / 0.97 | **0.137** / 0.98 |
| reference chain (adapted) | 0.183 / 0.97 | 0.274 / 0.96 | 0.161 / 0.98 | 0.166 / 0.98 | 0.429 / 0.86 | **0.214** / 0.95 | 0.190 / 0.96 |

- The cells that looked angle-dependent all return to about 1 (e.g. 1.64 → 0.97,
  1.80 → 0.96, 2.00 → 1.01 on the central shots).
- The unadapted two-term series beats every adapted chain except at the channel-1
  peg-legs.
- The reference chain's order-2 regressor, damped 100×, could only use a little of this.
- M1 − M2 still misses order 3 entirely and gets orders ≥ 4 wrong in sign (coefficients
  in THEORY 7). Iteration P0 ← P − P0AP reproduces the same partial sums.

**4. ρ(AP) > 1: edge modes, not grazing angles.** The series converges iff
ρ(AP) < 1 (THEORY 7). On the recommended data matrix and operator, ρ ≥ 1 at 62 of 109
frequencies (1.10–1.16 at 10–45 Hz, 1.41 at 37.8 Hz).
- **Where the modes are** (`srme/predict/eigen.py`, at 10, 15, 25, 37.8 and 45 Hz):
  - the eigenvectors with |λ| > 1 sit at the line ends: 41–58 % of their energy in the
    padded zone and 31–48 % at the last 120 shots, against 4–7 % in the centre;
  - their energy is at 30–60° (0–15° for the 37.8 Hz peak), at most 1 % beyond 60°,
    none evanescent.
- **Variants** (frequencies with ρ ≥ 1 / max ρ):
  - grazing tapers 60–75°, 45–60°, 60–75° + ε 0.1 (new option `operator.grazing_taper`):
    61–62 / 1.41, no effect;
  - tapered or two-sided extension: 58–62 / 1.28;
  - **padding off: 21 / 1.10** (about two thirds of the modes come from the padding);
  - ε = 1e-2: 40 / 1.30;
  - ε = 1e-1: 0 / 0.93;
  - taper 30–50°: 5 / 1.41.
- **Effect on the prediction** (M1 − M2, error / gain):
  - current operator: 0.118 / 0.99;
  - ε = 0.1: 0.391 / 0.67. The deghosting is too weak at every angle and the two terms
    no longer cancel correctly;
  - taper 30–50°: 0.777 / 0.32. It removes physical multiples; only near offsets
    survive (0.192).
- **Decision:** keep the operator as it is, with no taper and no ε change. The edge modes
  do not stop the two-term series from working. They matter for more terms, which can
  amplify them, and mostly at the left end, where the M1 − M2 error is already highest
  (0.194 vs 0.098–0.103).
- **Before adding a third term,** test damping the higher-order terms within reach of
  the line ends, and check that the term helps the centre without degrading the ends.

**Resources.**
- Each ρ sweep (109 frequencies, full eigenvalues of a 1039 × 1039 matrix) took 2–6 min
  and 0.9–1.6 GB; the eigen-analysis at five frequencies took 8 s.
- A data-matrix variant takes 10–20 s and 3.5–5.3 GB of disk; an operator variant
  under 1 s.
- Prediction, full line: order 1 about 2 min at 5.6–6.7 GB peak. **Order 2 about 4.5 min
  at 9.7–10.0 GB peak, above an 8 GB budget.** The order-2 path needs a memory reduction
  before it is used on smaller machines (done: streamed series, next section).

### The N-term series and the new default (`predict.series_terms`, 2026-10-09)
**Implementation.** `predict.series_terms: N` computes M^(N) = Σ_{n=1}^{N} (−1)^(n+1) P(AP)^n
(`srme/predict/series.py`); N = 1 is the one-pass prediction, unchanged. Each term is cut
to the record length before it becomes the left factor of the next one, so no product
wraps around. The order-2 path (`predict.order: 2`) now runs through the same engine.
- **Streaming.** The engine loops over frequency blocks. Terms 1..N−1 live in disk
  temporaries that are mapped only for one block or one column chunk at a time. Peak
  memory does not depend on N: in the tests, traced memory is 4.22 MB for N = 2 and
  4.23 MB for N = 4. On the full line, peak RSS is 3.18 GB for N = 3 (464 s) and 3.2 GB
  for N = 4 (554 s). **The old order-2 path peaked at 9.7–10.0 GB.**
- **Checks (`tests/test_series.py`).**
  - The coefficients c_k on known T_k match 1 − (−1)^N C(k−1, N).
  - The iteration P0 ← P − P0AP reproduces the partial sums.
  - N = 1 is bit-identical to the one-pass product.
  - The streamed order 2 is bit-identical to the direct computation.
  - On the full line, term 1 equals `predict/pred` and term 2 equals `predict@ord2/pred`
    bitwise.

**Choice of N (no adaptive subtraction, full line; error ratio / LS gain).**

| N | all | left 0–59 | centre 60–339 | right 340–399 |
|---|---|---|---|---|
| 1 | 0.438 / 1.17 | 0.456 | 0.435 | 0.438 |
| 2 | 0.118 / 0.99 | 0.194 | 0.098 | 0.103 |
| **3** | **0.103 / 0.99** | **0.186** | **0.080** | **0.081** |
| 4 | 0.103 / 0.99 | 0.186 | 0.080 | 0.081 |

- **N = 3 improves on N = 2 everywhere, and significantly.** The paired difference is
  −0.0178 [−0.0190, −0.0165] (blocks of 20 shots). The order-3 time window, all offsets,
  goes from 0.407 to 0.214, and its LS gain from 0.85 to 0.95.
- **N = 4 adds nothing.** Paired N4 − N3 is −0.0002, and every region agrees within
  ±0.001 (peg-legs: 0.214 → 0.213). Order ≥ 4 energy is negligible in the record, so
  the fourth term costs 20 % more run time for no gain.
- **The edge modes (ρ ≥ 1) do not hurt.** The third term improves the left end
  (0.194 → 0.186) and the right end (0.103 → 0.081) as well as the centre.
- **`series_edge_damping`** (off by default) weights the output of terms ≥ 3 by a cosine
  taper down to `value` over `length` m at each line end. It makes N = 3 and N = 4
  worse at both ends: 0.187–0.192 left, 0.085–0.096 right. The option stays for real
  data, where edge modes could grow faster.
- **Chosen: N = 3.**

**Adaptive chains on the N = 3 series.** Each chain was run in common offset with the
do-no-harm gate, and compared paired against the unadapted series. "None" is the series
subtracted as is (an empty chain, `adapt.chain: []`).

| centre 60–339 | error ratio | paired diff vs none [95 %] | E demult/gh | all | left | right |
|---|---|---|---|---|---|---|
| **none** | **0.080** | — | **0.922** | **0.103** | 0.186 | **0.081** |
| l1_match → curvelet_match | 0.083 | +0.004 [+0.001, +0.005] | 0.914 | 0.104 | **0.180** | 0.087 |
| hybrid | 0.143 | +0.063 | 0.888 | 0.165 | 0.259 | 0.140 |
| reference (2 × l2_local + order 2) | 0.144 | +0.064 [+0.048, +0.075] | 0.896 | 0.167 | 0.263 | 0.142 |

- The adaptive steps were tuned to correct the k-fold over-prediction of the one-pass
  model. Once the series has removed that error, they mostly add error. The reference
  and hybrid chains under-match: LS gain 0.98 vs 0.995, and 0.87 vs 0.96 on channel 1
  at 1.2–3.0 s, where the error rises from 0.233 to 0.403. The gate flags both
  reference steps.
- l1_match → curvelet_match is the only chain close to none. It is better on 10 % of the
  shots, slightly better at the left end (0.180 vs 0.186) and on primaries near channel 1
  (0.325 vs 0.343), but significantly worse overall and it removes 0.8 % more primary
  energy.
- **Where the chains still help: the channel-1 peg-legs.** The error is 0.214 for none,
  0.201 for reference, 0.189 for hybrid and 0.187 for l1cm. That case is too small to
  justify a chain that is worse everywhere else.
- The remaining error is correlated with the primaries (leak corr +0.51 in the centre),
  but its energy along gh is 0.2 % of the multiples. It is mostly near-offset error
  (0.193 at 0–1000 m in the centre, against 0.064 beyond 2000 m) at 1.8–3.5 s.

**New default (`configs/recommended.yaml`):** `predict.series_terms: 3` with an empty
adaptive chain. Compared with the previous default (reference chain on the one-pass
prediction plus `predict@ord2`), the full-line error drops from 0.183 to 0.103 and from
0.161 to 0.080 in the centre (E demult/gh 0.927 on the full line). The
`predict@ord2` variant is no longer needed. Keep the adaptive chains for real data,
where the wavelet, the source and the free-surface reflectivity differ from the
synthetic model; there, start from l1_match → curvelet_match.

**Resources (full line, one variant at a time).**
- Predict N = 3: 464 s, 3.18 GB peak. N = 4: 554 s, 3.2 GB.
- Empty chain: about 1 s.
- Reference chain: 140 s, 1.67 GB. Hybrid: 2458 s, 1.53 GB. l1cm: 2554 s, 1.54 GB.
- QC of the four candidates (streaming): 347 s, 3.44 GB.

### One-pass SRME: the best adaptive subtraction (`configs/onepass.yaml`, 2026-10-09)
**Goal.** Find the best adaptive chain for the industry-standard one-pass prediction
M1 = PAP, measured against a fixed reference: the 3-term series with no adaptive step
(`adapt@s3_none`, residual 0.103 overall, 0.080 in the centre). The ranking metric is
the gap to the reference: the paired difference of residual multiples, with
moving-block bootstrap intervals (blocks of 20 shots, centre region). Same ingest ..
operator stages as the reference; the one-pass prediction is `predict@p1`.

**Method.**
- All steps in the channel domain (common-offset sections, 400 shots each).
- Quick tests on 6 channels: near 1 and 6 (150, 275 m), mid 41 and 61 (1150, 1650 m),
  far 101 and 111 (2650, 2900 m). The new options `adapt.channels` and `qc.channels`
  restrict a run and its QC to those traces. In common-offset sections each channel is
  matched independently, so a subset run equals the full run on those channels
  (tested).
- 30 variants in 6 batches, then the top 2 on the full line.

**Screening (6 channels, centre, gap to the reference 0.097).**

| candidate | centre | gap | gate |
|---|---|---|---|
| M1 subtracted as is | 0.635 | +0.538 | — |
| `l2_global` | 0.313 | +0.216 | fail |
| previous chain without order 2 (2 zoned `l2_local`, gain cap) | 0.204 | +0.106 | fail |
| l1_match → curvelet_match | 0.236 | +0.138 | fail |
| `l2_local` sweep, best (0.5 s × 128 shots, 30 ms) | 0.185 | +0.087 | fail |
| `l2_local` sweep, worst (0.25 s × 32 shots, 60 ms) | 0.346 | +0.248 | fail |
| L1, 0.5 s × 256 shots, 30 ms | 0.166 | +0.069 | fail |
| L1, 0.5 s × 400 shots, 30 ms, `mu_rel` 0.1 | 0.175 | +0.077 | ok |
| … → curvelet_match | 0.149 | +0.052 | ok |
| … → curvelet_match, `neighbours_angle: 0` | 0.145 | +0.048 | ok |
| … → curvelet_match, 16 angles | 0.146 | +0.049 | ok |
| … → curvelet_match, `mu_rel` 0.3 | 0.145 | +0.048 | fail (E/gh) |
| … → curvelet_match (`neighbours_angle: 0`) × 2 | 0.142 | +0.045 | ok, E/gh 0.908 |
| L1 0.5 s × 256 shots → curvelet_separation | 0.261 | +0.164 | fail |
| L1 0.5 s × 256 shots → wavelet_unary_wiener | 0.170 | +0.073 | fail |

- **Fewer degrees of freedom is always better.** Wider windows in x and shorter filters
  win at every window length. Short windows (0.25 s), meant to hold one multiple order
  each, fit primaries (0.30–0.35); at near and mid offsets, 1.8–2.5 s, every L2 variant
  is worse than the raw M1 there.
- **The gate explains it.** With the true multiples as model, unregularised filters
  move away from them: residual 0.34 for `l2_global`, 0.12–0.17 for the zoned
  `l2_local` steps (0.05 allowed). Whole-section windows with `mu_rel` 0.1 pass.
- **The curvelet step does the rest** (0.175 → 0.149): its gains are dip-selective, so
  overlapping orders with different moveout get different gains. Its settings matter
  little (0.145–0.158).
- curvelet_separation, the wavelet step and a second curvelet pass did not help, or cost
  too many primaries. A Hilbert regressor was not tested: the one-pass error is in
  amplitude, not phase, and the operator is phase-correct.

**Full line (error ratio; gap = paired difference to the reference, centre, 95 %).**

| | centre | gap | near | mid | far | left | right | all | E/gh | gate |
|---|---|---|---|---|---|---|---|---|---|---|
| **reference (3 terms, no adaptation)** | **0.080** | — | 0.195 | 0.083 | 0.064 | 0.186 | 0.081 | 0.103 | 0.922 | ok |
| previous one-pass chain, no order 2 | 0.178 | +0.098 [+0.081, +0.111] | 0.384 | 0.209 | 0.144 | 0.272 | 0.194 | 0.197 | 0.914 | fail |
| L1 section (step 1 alone) | 0.148 | +0.069 [+0.063, +0.074] | 0.288 | 0.157 | 0.131 | 0.210 | 0.169 | 0.162 | 0.939 | ok |
| A: → curvelet_match | 0.129 | +0.049 [+0.039, +0.057] | 0.263 | 0.143 | 0.109 | 0.196 | 0.147 | 0.144 | 0.924 | ok |
| **B: → curvelet_match, `neighbours_angle: 0`** | **0.125** | **+0.045** [+0.035, +0.054] | 0.257 | 0.140 | 0.106 | 0.193 | 0.142 | **0.140** | 0.917 | ok |

Near / mid / far are thirds of the cable (0–990, 990–1980, 1980–2975 m). The screening
predicted the ranking and the gap (+0.052 and +0.048 on 6 channels).
- **Chosen: B** (`configs/onepass.yaml`). It is lowest everywhere; A keeps 0.7 % more
  primary energy (E/gh 0.924, the reference's level).
- **Against the previous one-pass chain:** centre 0.178 → 0.125 (−30 %), all 0.197 →
  0.140, left end 0.272 → 0.193 (the reference: 0.186).
- **The remaining gap is where multiple orders overlap.** At near and mid offsets,
  1.8–2.5 s: 0.34 / 0.26 against 0.25 / 0.16; after 2.5 s: 0.30 / 0.27 / 0.17 against
  0.23 / 0.15 / 0.10. M1 predicts order k k-fold; where orders overlap in time and dip,
  no gain can scale them 1, 1/2, 1/3 at once. The series does it exactly.
- **Channel 1 is worse:** peg-legs 0.28 against 0.214 (the chain under-matches, LS gain
  0.82), primaries 0.37 against 0.34.

**Parallel gathers (`adapt.workers`).** Each step runs its gathers in a process pool;
results are bit-identical to one worker (tested on every step type and the gate, and on
the full line). On this machine (i7-1355U: 2 performance + 8 efficiency cores, 15 W),
curvelet_match on 8 channels takes 152 / 103 / 89 / 91 s with 1 / 2 / 4 / 8 workers
(1.3 / 1.6 / 2.2 / 3.5 GB in total). The full-line step takes 1993 s with 1 worker and
1174 s with 8. The limit is the CPU, not the code: extra workers land on efficiency
cores while the chip clocks down. `onepass.yaml` uses 4.

**Resources.**
- `predict@p1`: 81 s, 6.1 GB peak (the one-pass path is not streamed).
- L1 section step, full line: 50 s, 1.5 GB (20 s with 4 workers). Curvelet step: see
  above.
- Screening: L2 / L1 variants 4–11 s, curvelet chains 100–220 s on 6 channels. QC of a
  batch: 50–880 s and 3.2–8.0 GB (8.0 GB with 14 candidates; batches were then capped at
  6, and the gate reruns of curvelet steps dominate the time).
- Full-line QC of 5 candidates (streaming, figures and error QC): 425 s, 3.8 GB.

### Cost
L2: about 0.27 s per gather of 114 × 876 samples, i.e. about 2 min for 400
shots, plus writing three cubes and two SU files (about 0.5 GB). L1: see above.

## Stage 5 — qc

- **One mute for everything.** fs, pred, matched, mult, demult, p0 and gh all get
  the same mute before any metric or figure. The mute is your offset→time curve
  (piecewise linear, flat beyond the ends) with an 80 ms cosine ramp starting *at*
  the curve (`mute_side: after`). Nothing above the curve survives, so the
  reference's −25 dB model error before ~1.2 s is excluded.
- **Metrics.** For each shot the stage accumulates energies and cross products
  per time window × offset band, so any region is an exact sum:
  - residual multiples = rms(demult − gh)/rms(mult);
  - primary damage = corr(demult, gh) and E(demult)/E(gh);
  - prediction fidelity = corr(matched, mult) and corr(pred, mult).

  Both the adapt output `demult` and the iterative-SRME `p0` are evaluated if
  present. The stage runs on whatever stage outputs exist.
- **Regions.** `left_edge`, `centre`, `right_edge` and `all`. The edge width is
  derived from the geometry: ⌈max offset / (2 × shot step)⌉ shots, i.e. 60 shots
  (1.5 km) for this line.
  - The cable trails the source, so a shot's surface-bounce points lie up to half
    the cable length *behind* it. For shots at the line start those points fall
    before the first shot, where the data matrix has no column.
  - On the analytic layer (cable 1025 m, 21 edge shots), residual multiples go
    from about 1.1 at the first shot (no improvement) to 0.06–0.10 in the centre,
    and 0.15 at the far end. Expect the same pattern over the first ~60 real shots.
- **Focus cases.** Defaults are the channel-1 peg-legs (3.20–3.40 s) and the
  primaries they come from (2.60–2.80 s, primary damage), each with a zoom figure.
- **Figures.** All compared panels use a common clip (99th percentile of the muted fs).
  - Shot gathers and common-offset sections (channels 1, 10, 60, 110), panel order
    fs | pred | matched | mult | demult | (p0) | gh | demult − gh.
  - Focus zooms.
  - Average amplitude spectra.
  - Residual multiples vs shot x, with the edge boundaries marked.
- **Known artifact.** Truncation of the surface sum at the ends of the shot range
  produces X-shaped diffraction-like arcs in the prediction, visible on
  common-offset sections. Part of them survives adaptive subtraction.
  - `predict.edge_taper` (m, step `predict`) applies a cosine taper to the surface integral at
    both ends of the inner grid.
  - Measured on a 96-shot analytic layer: one-pass + adapt, residual multiples
    after the QC mute, 21 edge shots per side.

    | taper | centre | right edge | left edge (cable side) | all |
    |---|---|---|---|---|
    | 0 | 0.085 | 0.096 | 0.784 | 0.375 |
    | 50 m | 0.084 | 0.093 | 0.827 | 0.394 |
    | 100 m | 0.087 | 0.089 | 0.869 | 0.414 |
    | 250 m | 0.104 | 0.115 | 1.053 | 0.501 |
    | 500 m | 0.161 | 0.218 | 1.144 | 0.558 |
    | 1000 m | 0.255 | 0.342 | 1.171 | 0.602 |

  - The taper removes genuine contributions near the ends, which costs more
    than the arcs it suppresses. At 50–100 m it is neutral within ±0.01 in the
    centre and at the far end, and worse at the line start. **Default: off.**
    It is kept as an option to compare on the real data, where the geology
    differs from a flat layer (the runbook has an optional run).

### Cost
- Metrics read every cube once: about 7 × 170 MB, roughly 1–2 min for 400 shots.
- Figures: about 1 min.
