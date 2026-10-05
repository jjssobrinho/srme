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
