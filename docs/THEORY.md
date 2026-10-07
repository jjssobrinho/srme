# Theory and conventions

This file states the equations exactly as the code implements them. Section 9 lists
where each one is checked numerically. References are in section 10.

## 1. Fourier convention

Time to frequency uses numpy's sign:

$$X(f) = \sum_{n=0}^{N_{fft}-1} x(t_0 + n\,\Delta t)\, e^{-i 2\pi f n \Delta t}, \qquad \omega = 2\pi f .$$

- A delay τ multiplies the spectrum by $e^{-i\omega\tau}$, and $\partial_t \leftrightarrow +i\omega$.
- The DFT has no Δt factor, so $X_{DFT} \approx X_{CFT}/\Delta t$, where
  $X_{CFT}(\omega)=\int x(t)e^{-i\omega t}dt$. Analytic Green's functions are continuous
  transforms (CFT); data are DFTs. Section 6 shows that Δt cancels in A.
- Spatial transforms along the surface: $\tilde u(k_x) = \sum_j u(x_j) e^{-i k_x x_j}$
  (numpy `fft`). The Δx of the surface integral is kept explicitly in A (section 6).
- Time zero-padding: $N_{fft} \ge 2N_s$ ($876 \to 1760$), so a product of two records,
  which is at most $2N_s-1$ samples long, does not wrap around. Iterates of iterative
  SRME are cut back to $N_s$ samples after every iteration.

With this sign, outgoing waves are $\propto e^{-ikr}$, $k=\omega/c$, and
$k_z = \sqrt{k^2-k_x^2}$ (real, ≥ 0, for propagating waves; the evanescent part is
discarded).

## 2. Geometry and the data matrix

- z points downward. The free surface is at z = 0. Sources and receivers are at the
  same depth d = 7.5 m.
- Surface positions lie on a regular grid $x_i = x_0 + i\,\Delta x$ with Δx = 25 m.
- For each frequency, the data matrix is

$$\mathbf P(\omega)_{rs} = P(x_r, x_s, \omega), \quad \text{row } r = \text{receiver},\ \text{column } s = \text{source}$$

  (Berkhout 1982 convention). Here $x_r$ runs over all 519 grid nodes and $x_s$ over
  the shot positions.
- A column is a shot gather; a row is a common-receiver gather.
- Reciprocity (same depth, monopole source and pressure receiver, so the same type):
  $P(x_r,x_s)=P(x_s,x_r)$, i.e. $\mathbf P_{KS} = \mathbf P_{KS}^T$ on the block of shot
  nodes K. It is used to fill receivers ahead of the source (Fokkema & van den Berg 1993).

## 3. Forward model

- Medium: acoustic, constant density, 2D. Sources are point sources in (x, z), i.e.
  line sources in 3D.
- The data are

$$P(x_r,x_s,\omega) = S(\omega)\, G_{fs}(x_r, d\,;\, x_s, d\,;\, \omega),$$

  where S is the source signature in data units and $G_{fs}$ is the Green's function
  of the medium *with* the free surface (pressure release, p = 0 at z = 0).
- The 2D Green's function satisfies $(\nabla^2 - c^{-2}\partial_t^2)\,g = -\delta(x)\delta(z)\delta(t)$, so

$$g(r,t)=\frac{H(t-r/c)}{2\pi\sqrt{t^2-r^2/c^2}}, \qquad G(r,\omega) = -\tfrac{i}{4}\,H_0^{(2)}(kr),$$

  with the plane-wave expansion

$$G(\omega) = \frac{1}{2\pi}\int \frac{e^{-ik_z|z-z'|}}{2ik_z}\, e^{-ik_x(x-x')}\,dk_x .$$

- The direct wave (used to calibrate S) is $P_{dir}(h) = S\,[\,G(h) - G(\sqrt{h^2+4d^2})\,]$:
  the source plus its free-surface image, which carries −1.
- In this dataset $P_{dir} = 0.5\cdot10^6\cdot$ `shotwat`. The 0.5 comes from the mirror
  formulation and 10⁶ from the SU scaling, both as specified by the user.

## 4. Where the free-surface −1 enters

The free surface enters exactly twice. Both times it is the pressure-release
reflection coefficient $R^\cap=-1$ for upgoing waves at z = 0.

1. **Ghosts.** For an upgoing plane wave reaching the receiver depth and the
   downgoing wave leaving the source, the −1 is part of the ghost operators
   (section 5). These belong to every event, primaries included.
2. **Surface multiples.** At the surface reflection point between two subsurface
   legs, the −1 appears explicitly in A (section 6).

$P_0$ (the target of SRME) is the data with all reflections at z = 0 *except* those
within the source and receiver ghosts removed. This matches the reference `gh` dataset.

## 5. Ghost and source operators (k_x domain)

Using the plane-wave expansion, with up/down fields referenced to z = 0:

- **Source side.** A point source of strength S at depth d, together with its image
  (−1 at −d), radiates below the source the downgoing field
  $$S^+(k_x,\omega) = S(\omega)\,\frac{e^{ik_zd}-e^{-ik_zd}}{2ik_z} = S(\omega)\,\frac{2i\sin(k_z d)}{2ik_z}.$$
- **Receiver side.** An upgoing wave of amplitude U at z = 0, together with its
  surface reflection (−U), gives the pressure at depth d
  $$p(d) = U\,(e^{ik_zd}-e^{-ik_zd}) = D\,U,\qquad D(k_x,\omega)=2i\sin(k_z d).$$

$|D|^2 = 4\sin^2(k_z d)$ is the usual $[2\sin(\pi f\tau)]^2$ ghost amplitude at
vertical incidence, with τ = 2d/c = 10 ms.

The *phase* matters. The causal form $1-e^{-2ik_zd} = e^{-ik_zd}\,D$ refers the
wavefield to depth d instead of z = 0. Using it in A shifts the prediction by
2d/c = 10 ms (tested, section 9).

## 6. The SRME relation and the operator A

This follows Berkhout's (1982) operator notation and Verschuur et al. (1992), with
upgoing fields at z = 0. The subsurface (everything below z = 0, excluding the free
surface) has transfer operator $\mathbf X_0$ (downgoing at z = 0 to upgoing at z = 0).
Then

$$\mathbf P^- = \mathbf X_0\,\big(\mathbf S^+ + R^\cap\,\mathbf P^-\big), \qquad \mathbf P = \mathbf D\,\mathbf P^-, \qquad \mathbf P_0 = \mathbf D\,\mathbf X_0\,\mathbf S^+ .$$

Eliminating $\mathbf X_0$:

$$\boxed{\ \mathbf P - \mathbf P_0 = \mathbf P_0\,\mathbf A\,\mathbf P,\qquad \mathbf A = (\mathbf S^+)^{-1} R^\cap\, \mathbf D^{-1}\ }$$

In the k_x domain $\mathbf S^+$ and $\mathbf D$ are diagonal (laterally invariant near
surface). Products of operators are spatial convolutions over the surface coordinate
$x_k$ (the "inner" index), discretised as $\int dx_k \to \sum_k \Delta x$. Therefore

$$\boxed{\ A(k_x,\omega) = -\,\Delta x\; \frac{2ik_z}{S(\omega)\,[\,2i\sin(k_z d)\,]^2}\ }$$

It is applied along $x_k$ to the right-hand factor:

$$M_{rs} = \sum_k P_{rk}\,\big(\mathcal A\,P\big)_{ks}, \qquad (\mathcal A P)_{\cdot s} = \mathcal F_x^{-1}\big[A(k_x,\omega)\,\mathcal F_x[P_{\cdot s}]\big].$$

Term by term:

| factor | origin |
|---|---|
| −1 | $R^\cap$, free surface at the multiple's bounce point |
| Δx | discretised surface integral (shot spacing of the inner grid) |
| $2ik_z$ | from $1/(2ik_z)$ in the plane-wave Green's function: converts the monopole source of the right leg into the dipole (downgoing-wave) source that the surface reflection actually is. Equivalent to the Rayleigh II identity $G(\text{mirror path}) = 2ik_z\int G\,G\,dx$. |
| $[2i\sin(k_zd)]^2$ | receiver ghost of the left leg and source ghost of the right leg at $x_k$ (both legs share $k_x$ at the specular point) |
| $S(\omega)$ | one source signature: P·P contains $S^2$, and M contains S |

**Δt bookkeeping.** With DFT data, $P_{DFT}=P_{CFT}/\Delta t$ and
$M_{DFT}=M_{CFT}/\Delta t$, so $M_{DFT}=P_{DFT}\,(\Delta t\,A_{CFT})\,P_{DFT}$.
Calibrating $S_{DFT}=P^{dir}_{DFT}/G_{CFT}=S_{CFT}/\Delta t$ gives
$A_{DFT}=-\Delta x\,2ik_z/(S_{DFT}D^2)=\Delta t\,A_{CFT}$. So the formula above is used
unchanged with $S_{DFT}$, and Δt never appears explicitly.

**Options.**
- *Vertical incidence:* $k_z\to k$ everywhere, so A(ω) is a scalar per frequency.
  The missing cosθ and the angle-dependent ghosts are left to adaptive subtraction.
- *Scalar:* $A = +\Delta x\,2ik\,a_0$. For a zero-phase wavelet,
  $S D^2 = -4S\sin^2(kd)$ is real and negative, so this is phase-correct and leaves
  only the amplitude spectrum to adaptive subtraction. Dropping $2ik$ would rotate
  the prediction by 90°.
- *Stabilisation:* $1/Q \to \bar Q/(|Q|^2+\varepsilon \max|Q|^2)$ with
  $Q = S D^2/(2ik_z)$-type denominators (ε = 10⁻³). A band taper is applied
  (2–5 Hz and 55–60 Hz corners).

## 7. One-pass and iterative SRME

- **Series.** $\mathbf P = \mathbf P_0(\mathbf I-\mathbf A\mathbf P_0)^{-1} = \mathbf P_0 + \mathbf P_0\mathbf A\mathbf P_0 + \mathbf P_0\mathbf A\mathbf P_0\mathbf A\mathbf P_0+\dots$
  The k-th term holds the multiples with k surface bounces.
- **One pass.** $\mathbf M_1=\mathbf P\mathbf A\mathbf P = \sum_{k\ge1} k\,\mathbf P_0(\mathbf A\mathbf P_0)^k$.
  It is exact for first-order multiples and overpredicts k-th order multiples by a
  factor k. Adaptive subtraction is expected to absorb this.
- **Iterative.** Verschuur & Berkhout 1997:
  $\mathbf P_0^{(i+1)} = \mathbf P - \mathbf P_0^{(i)}\mathbf A\mathbf P$, starting from
  $\mathbf P_0^{(0)}=\mathbf P$, with fixed point $\mathbf P_0=\mathbf P(\mathbf I+\mathbf A\mathbf P)^{-1}$.
  It converges when the spectral radius of AP is below 1. The output is
  $\mathbf M=\mathbf P-\mathbf P_0^{(n)}$. A correct absolute A (amplitude and phase) is
  required, so the deterministic operator is mandatory here.
- **Cable-end truncation.** The left factor $P(x_r, x_k)$ exists only for
  $|x_k-x_r|\le h_{max}$. The sum over $x_k$ therefore stops abruptly, and the
  non-cancelling end-point contribution is an event that follows the cable-end
  traveltime, not a stationary (physical) path, so its moveout differs from that of
  any real multiple (reverse dip on mid/far offsets). A cosine taper of $P$ over
  the last metres before $h_{max}$ (`datamatrix.offset_taper`) turns the sharp end
  into a smooth one, which weakens the end-point term (Bleistein & Handelsman
  1975, end-point contributions in stationary phase; Dragoset et al. 2010 on
  aperture truncation in SRME).
- **Line-end truncation.** The sum over $x_k$ also runs only over shot positions. For
  the first shots of a line with the cable behind the source, the stationary bounce
  points lie partly before the first shot: those multiples are under-predicted, and
  the end point $x_k = x_{first}$ adds a half-diffraction with traveltime
  $t_P(x_r, x_{first}) + t_P(x_{first}, x_s)$. The line extension
  (`datamatrix.extend_left/right`, `replicate`) adds virtual shots that copy the edge
  gather, $P(x_r, x_v) \approx P(x_r + x_e - x_v, x_e)$ — exact for a laterally
  invariant earth, an approximation otherwise — and pushes the end point far away.

## 8. 2D versus 3D

- **Form of A.** The plane-wave Green's function $e^{-ik_z|z|}/(2ik_z)$ has the same
  form in 2D and 3D, so A has the same form. In 3D, $k_z=\sqrt{k^2-k_x^2-k_y^2}$ and the
  surface sum runs over an area, Δx·Δy.
- **This data set is truly 2D** (FD on the 2D wave equation, line sources). The 2D
  operator above is therefore exact, and the $2ik_z$ factor (a full iω) is *not* a 3D→2D
  correction.
- **What the 3D→2D correction is.** For 3D point-source data on a 2D line ("2.5D"), the
  crossline integral over y is not sampled. Stationary phase at y = 0 gives, per surface
  bounce,
  $$\int G_3(r_1)\,G_3(r_2)\,dy \approx G_3(r_1)\,G_3(r_2)\,\sqrt{\tfrac{2\pi\sigma}{k}}\,e^{-i\pi/4}
  = G_3 G_3\,\sqrt{2\pi\sigma c}\,(i\omega)^{-1/2},\qquad \sigma=\frac{r_1 r_2}{r_1+r_2}.$$
  This is a −45° phase shift, an ω^(−1/2) tilt, and an amplitude √σ ≈ √(v t / 4) (equal
  legs: exact for a water-layer multiple at zero offset). It is implemented as
  `predict.correction_25d`, applied automatically for `dataset.propagation: 3d`
  (Riley & Claerbout 1976; Dragoset & Jeričević 1998; Bleistein et al. 2001). It is
  not applied to the Marmousi data, which are a true 2D experiment.
- **Verified** on an analytic 3D water layer (point sources, receivers on a line):
  - 2D prediction of the first-order multiple at zero offset: correlation 0.71, amplitude 0.006;
  - with the correction: correlation 0.9999, amplitude 1.000;
  - full chain on a 3D survey: correlation 0.694 → 0.952 (`tests/test_predict.py`).

## 9. Numerical checks (tests/)

| equation | check |
|---|---|
| plane-wave expansion of $G=-\tfrac i4H_0^{(2)}(kr)$ with $1/(2ik_z)$ | quadrature (propagating + evanescent), ratio 1.00000 at three points (scratch check) |
| $G(\text{mirror}) = 2ik\cos\theta\int GG\,dx$ (2D) | direct quadrature with Hankel functions, three geometries (scratch check) |
| boxed A, k_x form | analytic image-method water layer (H = 450 m, R = 0.5, d = 7.5 m, Δx = 25 m): $P_0AP$ = true multiples to 2·10⁻³ at 8/15/25 Hz, offsets 0/1/2.5 km (`test_kx_operator_exact_on_analytic_water_layer`) |
| ghost phase | the causal ghost form gives a ratio $e^{i\omega\cdot 10\,\text{ms}}$ (scratch check, documented in DESIGN.md) |
| one pass $= APP$, iterative → $P_0$ | random symmetric matrices with ρ(AP) < 1, both A forms |
| no wrap-around | frequency product vs. explicit time convolution |
| one pass overpredicts k-th order by k | 1D reverberation with an analytic spike series |
| S calibration | synthetic direct wave with known scale and delay |
| 2.5D correction | analytic 3D water layer: first-order multiple at zero offset, corr 0.9999, amplitude 1.000 |
| ghost-free operator | A_dg = A·g_s·g_r = −Δx 2ik_z / S (identity per k_x) |

## 10. References

I've given these from memory. Please check the details (volume and pages) before
citing them.

- Berkhout, A.J., 1982, *Seismic Migration: Imaging of Acoustic Energy by Wave Field
  Extrapolation, A: Theoretical Aspects*, 2nd ed., Elsevier. (Data-matrix and
  detector/source operator notation.)
- Riley, D.C., and J.F. Claerbout, 1976, 2-D multiple reflections: Geophysics, 41(4),
  592–620.
- Verschuur, D.J., A.J. Berkhout, and C.P.A. Wapenaar, 1992, Adaptive surface-related
  multiple elimination: Geophysics, 57(9), 1166–1177.
- Berkhout, A.J., and D.J. Verschuur, 1997, Estimation of multiple scattering by
  iterative inversion, Part I: Theoretical considerations: Geophysics, 62(5), 1586–1595.
- Verschuur, D.J., and A.J. Berkhout, 1997, Estimation of multiple scattering by
  iterative inversion, Part II: Practical aspects and examples: Geophysics, 62(5),
  1596–1611.
- Fokkema, J.T., and P.M. van den Berg, 1993, *Seismic Applications of Acoustic
  Reciprocity*, Elsevier. (Reciprocity and representation theorems, free-surface
  multiple elimination.)
- Weglein, A.B., F.A. Gasparotto, P.M. Carvalho, and R.H. Stolt, 1997, An
  inverse-scattering series method for attenuating multiples in seismic reflection
  data: Geophysics, 62(6), 1975–1989. (Free-surface series; the same obliquity and
  ghost factors appear.)
- Dragoset, W.H., and Ž. Jeričević, 1998, Some remarks on surface multiple
  attenuation: Geophysics, 63(2), 772–789. (Practical SRME, 2D vs 3D.)
- Ikelle, L.T., and L. Amundsen, 2005, *Introduction to Petroleum Seismology*, SEG.
  (Ghosts, up/down decomposition, free-surface demultiple.)
- Verschuur, D.J., 2013, *Seismic Multiple Removal Techniques: Past, Present and
  Future*, revised ed., EAGE.
- Bleistein, N., J.K. Cohen, and J.W. Stockwell, 2001, *Mathematics of
  Multidimensional Seismic Imaging, Migration, and Inversion*, Springer. (2.5D.)
- Bleistein, N., and R.A. Handelsman, 1975, *Asymptotic Expansions of Integrals*,
  Holt, Rinehart and Winston (Dover 1986). (Stationary phase, end-point terms.)
- Dragoset, B., E. Verschuur, I. Moore, and R. Bisley, 2010, A perspective on 3D
  surface-related multiple elimination: Geophysics, 75(5), 75A245–75A261.
  (Aperture and truncation effects.)
- Hampson, D., 1986, Inverse velocity stacking for multiple elimination: J. Can. Soc.
  Expl. Geophys., 22, 44–55. (Parabolic Radon, used for near offsets.)
- Sacchi, M.D., and T.J. Ulrych, 1995, High-resolution velocity gathers and
  offset-space reconstruction: Geophysics, 60(4), 1169–1177. (Sparse Radon, IRLS.)
- Guitton, A., and D.J. Verschuur, 2004, Adaptive subtraction of multiples using the
  L1-norm: Geophysical Prospecting, 52(1), 27–38. (Planned L1 option.)
