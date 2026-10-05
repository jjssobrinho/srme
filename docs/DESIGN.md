# Design notes

## Stage 2 — precondition

### Direct wave
`exact` (default): `pre = fs - 0.5e6 * shotwat`. Exact up to float32 rounding.
`precondition_qc.json → direct` reports the rms ratio in a window around the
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

### Cost (400 shots, single thread)

| Mode | Time | Peak RAM |
|---|---|---|
| One pass | about 0.11 s/frequency × 423 ≈ 1 min, plus reading P_f (0.7 GB) | about 0.7 GB |
| Iterative | about 1–1.5 min per iteration | about 3 GB (P, A·P, P0 and the update in complex64) |
