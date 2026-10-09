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
- Time zero-padding: $N_{fft}$ = the next fast FFT length $\ge$ `pad_factor` $\cdot N_s$
  (default 2; $876 \to 1800$), so a product of two records,
  which is at most $2N_s-1$ samples long, does not wrap around. Iterates of iterative
  SRME are cut back to $N_s$ samples after every iteration.

With this sign, outgoing waves are $\propto e^{-ikr}$, $k=\omega/c$, and
$k_z = \sqrt{k^2-k_x^2}$ (real, ≥ 0, for propagating waves; the evanescent part is
discarded).

## 2. Geometry and the data matrix

- z points downward. The free surface is at z = 0. Sources and receivers are at the
  same depth d = 7.5 m.
- Surface positions lie on a regular grid $x_i = x_0 + i\,\Delta x$. Δx is the shot step
  of the input gathers: 25 m as recorded, or 12.5 m after `regrid` (the recommended
  setting).
- For each frequency, the data matrix is

$$\mathbf P(\omega)_{rs} = P(x_r, x_s, \omega), \quad \text{row } r = \text{receiver},\ \text{column } s = \text{source}$$

  (Berkhout 1982 convention). Here $x_r$ runs over all grid nodes and $x_s$ over the
  shot positions on that grid. The nodes are:
  - the real line;
  - with `datamatrix.extend_left` / `extend_right`, virtual shots replicating the edge
    gathers beyond the line ends.

  When every node has a shot (after `regrid`), $\mathbf P$ is square.
- Sizes in the recommended 400-shot run:
  - nodes: 799 real nodes (400 shots at 25 m regridded to 12.5 m) + 240 virtual nodes
    (3000 m extension) = 1039;
  - $\mathbf P(\omega)$: 1039 × 1039 per frequency;
  - frequencies: 433 (0–60 Hz, Δf = 1/(1800 Δt) ≈ 0.139 Hz);
  - stored as `datamatrix/P_f.npy` [freq, grid_node, shot] = [433, 1039, 1039],
    complex64, 3.7 GB.

  Without regrid or extension (25 m), the same line has 519 nodes: 400 shot nodes
  plus 119 for the 2975 m of cable behind the first shot. In the recommended run,
  that cable side is covered by the 3000 m extension (grid origin at 1000 m, 3000 m
  before the first shot at 4000 m).
- **A** (section 6) is diagonal in $k_x$ and stored per frequency and wavenumber,
  `operator/A.npy` [freq, kx]. The surface axis is zero-padded to
  $N_{k_x}$ = the next fast FFT length $\ge$ `kx_pad` × nodes (default 2: $1039 \to 2160$),
  so the convolution along $x_k$ does not wrap around. In space, A is a 1039 × 1039
  convolution (Toeplitz) matrix per frequency; it is never formed.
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

**Obliquity is already in A.** The surface integral contains a normal derivative
(Rayleigh II): the downgoing wavefield at the bounce point is a dipole source. In the
$k_x$ domain this is the factor $2ik_z = 2ik\cos\theta$, with
$\cos\theta = k_z/k = \sqrt{1 - (v k_x/\omega)^2}$ the propagation angle at the bounce
point, applied along the summation coordinate $x_k$. The ghosts are angle-dependent too:
$2i\sin(k_z d) = 2i\sin(kd\cos\theta)$, i.e. a delay $\tau(\theta) = 2d\cos\theta/v$.
- **Evanescent region:** $|k_x| \ge k$ is set to zero (hard cut), and the deghosting
  $1/[2i\sin(k_z d)]^2$ is ε-stabilised.
- **Grazing limit:** near the cut, $2ik_z/[2i\sin(k_z d)]^2 \approx -i/(2 k_z d^2)$ grows like
  $1/k_z$ until the stabilisation takes over.
- **Not a missing cos θ (2026-10-08):** an amplitude over-prediction growing with offset
  and time (1.1 at near offsets, 1.3 at mid offsets, 1.8 at far offsets late) looked like
  a missing 1/cos θ, but A already contains cos θ. The analytic water-layer test (section
  9) matches to 2e-3 at offsets up to 2.5 km. The over-prediction is the truncated series
  of section 7: it vanishes when the second term is subtracted (DESIGN.md).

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

- **Series.** $\mathbf P = \mathbf P_0(\mathbf I-\mathbf A\mathbf P_0)^{-1} = \sum_{k\ge0} \mathbf T_k$,
  $\mathbf T_k = \mathbf P_0(\mathbf A\mathbf P_0)^k$: the k-th term holds the multiples with k
  surface bounces (order k). The multiples are
  $\mathbf M = \mathbf P - \mathbf P_0 = \mathbf P\mathbf A\mathbf P(\mathbf I+\mathbf A\mathbf P)^{-1}
  = \sum_{n\ge1} (-1)^{n+1}\, \mathbf P(\mathbf A\mathbf P)^n$.
- **Order content of each term.** Expanding every P into its orders and counting the ways
  to place n surface bounces among k gives
  $\mathbf P(\mathbf A\mathbf P)^n = \sum_{k\ge n} \binom{k}{n}\, \mathbf T_k$.
- **One pass.** $\mathbf M_1 = \mathbf P\mathbf A\mathbf P = \sum_k k\,\mathbf T_k$: exact for the
  first order, order k over-predicted by a factor k.
- **Truncated series.** With $\mathbf M_n = \mathbf P(\mathbf A\mathbf P)^n$, the N-term partial
  sum $\sum_{n=1}^{N}(-1)^{n+1}\mathbf M_n$ weights order k by

  $$c_k^{(N)} = \sum_{n=1}^{N}(-1)^{n+1}\binom{k}{n} = 1 - (-1)^N\binom{k-1}{N} .$$

  | order k | 1 | 2 | 3 | 4 | 5 |
  |---|---|---|---|---|---|
  | N = 1, $\mathbf M_1$ | 1 | 2 | 3 | 4 | 5 |
  | N = 2, $\mathbf M_1 - \mathbf M_2$ | 1 | 1 | **0** | −2 | −5 |
  | N = 3, $+\mathbf M_3$ | 1 | 1 | 1 | 2 | 5 |
  | N = 4, $-\mathbf M_4$ | 1 | 1 | 1 | 1 | **0** |

  After two terms the residual is
  $-\sum_{k\ge3}\binom{k-1}{2}\mathbf T_k = -(\mathbf T_3 + 3\mathbf T_4 + 6\mathbf T_5+\dots)$:
  order 3 is missing entirely (not over-predicted) and order ≥ 4 has the wrong sign. In
  general N terms are exact up to order N. The first error is $-(-1)^N\mathbf T_{N+1}$:
  order N+1 is missing for even N and doubled for odd N.
- **Iterative = partial sums.** Verschuur & Berkhout 1997:
  $\mathbf P_0^{(i+1)} = \mathbf P - \mathbf P_0^{(i)}\mathbf A\mathbf P$, from $\mathbf P_0^{(0)}=\mathbf P$.
  By induction $\mathbf M^{(i)} = \mathbf P - \mathbf P_0^{(i)} = \sum_{n=1}^{i}(-1)^{n+1}\mathbf M_n$:
  - iteration 1 is the one-pass $\mathbf M_1$;
  - iteration 2 is $\mathbf M_1 - \mathbf M_2$;
  - iteration 3 is $\mathbf M_1 - \mathbf M_2 + \mathbf M_3$.

  The algebra and the cost (one matrix product per term or iteration) are the same.
  Practical iterative SRME differs only when an adaptive subtraction is inserted between
  iterations, or when $\mathbf P_0^{(i)}$ is otherwise modified. A correct absolute A
  (amplitude and phase) is required, so the deterministic operator is mandatory.
- **Convergence.** The infinite series and the iteration converge as operator series iff
  the spectral radius $\rho(\mathbf A\mathbf P) < 1$ at every frequency. For a water layer with
  reflection R, $\mathbf A\mathbf P_0$ has eigenvalues λ of modulus about |R|, and
  $\mathbf A\mathbf P = \mathbf A\mathbf P_0(\mathbf I-\mathbf A\mathbf P_0)^{-1}$ has eigenvalues
  λ/(1−λ): $\rho$ between |R|/(1+|R|) and |R|/(1−|R|), 0.16–0.23 for R = 0.19.
  - **Measured on the recommended data matrix and operator** (Q = AP on the 1039 shot
    nodes, full eigenvalues at 109 of 433 frequencies): ρ < 0.05 below 5 Hz, median 0.58
    at 5–10 Hz, **1.10–1.16 (max 1.41 at 37.8 Hz) at 10–45 Hz**, 0.22 at 45–60 Hz. ρ ≥ 1
    at 62 of the 109 frequencies.
  - So between 10 and 45 Hz the operator series does not converge. The water-layer value
    is only a reference: below the mute, Marmousi's primaries carry as much energy as its
    multiples, so physical eigenvalues well above 0.23 are possible.
  - **Where the |λ| > 1 modes are** (eigen-analysis at 10, 15, 25, 37.8 and 45 Hz;
    `srme/predict/eigen.py`, 2026-10-09):
    - they are **edge modes of the finite data matrix**: 41–58 % of their energy is in the
      padded zone and 31–48 % at the last 120 shots, against 4–7 % in the line centre;
    - their energy is at 30–60° (45 % at 0–15° for the 37.8 Hz peak), not at grazing
      angles: at most 1 % beyond 60°, none evanescent.
  - **Which term creates them** (ρ at 109 frequencies; ρ ≥ 1 at 62 for the current
    operator):

    | variant | frequencies with ρ ≥ 1 | max ρ |
    |---|---|---|
    | grazing taper 60–75°, 45–60°, or 60–75° + ε 0.1 | 61–62 | 1.41 |
    | tapered or two-sided extension | 58–62 | 1.28 |
    | padding off | 21 | 1.10 |
    | ε = 1e-2 | 40 | 1.30 |
    | ε = 1e-1 | 0 | 0.93 |
    | taper 30–50° | 5 | 1.41 |

    The padding causes about two thirds of them; a grazing taper has no effect.
  - **Removing them costs more than they do.** ε = 0.1 weakens the deghosting at every
    angle: the M1 − M2 error rises from 0.118 to 0.391 (gain 0.67). The 30–50° taper
    removes physical multiples (gain 0.3 at far offsets). The modes do not prevent the
    two-term sum from working (error 0.118, gain 0.99); where they live, the left end,
    its error is highest (0.194). They matter for more terms, which amplify them.
- **Why truncation still works.** Within a record of length $t_{max}$ the series is
  finite: order k arrives no earlier than $(k+1)\,t_{wb}$, with $t_{wb}$ the water-bottom
  two-way time (about 0.60 s here). Only $k \le t_{max}/t_{wb} - 1 \approx 4$ water-bottom
  orders fall inside 3.5 s, and each product is cut to the record length (no
  wrap-around). N ≥ 4 terms are therefore exact for those orders in exact arithmetic.
  With ρ > 1 in some modes, though, every extra term can amplify non-physical
  components by up to that factor, so the useful N is measured, not assumed (DESIGN.md).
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
| log-Gabor frame (11.1, 11.4) | Σ Ψ² = 1, reconstruction and Parseval to 1e-15, dot-product ratio 1, no band-scale wrap (< 1e-5) at either trace end (`tests/test_wavelet_wiener.py`) |
| unary Wiener (11.2, 11.3) | constant scale recovered exactly; A(f)·e^{i30°} recovered per scale (2 %, 0.5°); ε limits exact (1/(1+ε_rel) shrinkage, ε → ∞ subtracts nothing); integer lag of 12 ms found |
| wedge frame, real and complex (12.1, 12.2) | reconstruction, Parseval and dot product to 1e-10 for odd and even padded sizes, including 120 × 876; patch blending exact for identity operators (`tests/test_curvelet.py`) |
| curvelet steps (12.4, 12.5) | per-dip gains 0.8 / 1.3 recovered to 0.5 %; monotone objective; FISTA faster than ISTA; μ limits exact |
| series (7) | partial sums = Σ c_k T_k with the table's c_k on known orders; iteration P0 ← P − P0AP from P0 = P equals the partial sums (float32); one term bit-identical to the one-pass product; streamed order 2 bit-identical to the direct computation; traced memory equal for N = 2 and 4 (`tests/test_series.py`) |
| ρ(AP) (7) | periodic water layer: ρ = max |λ/(1−λ)| to 1e-8 (`tests/test_eigen.py`) |
| invariance (13) | one-window `l2_local` = `l2_global`, `l1_match` local = global, wavelet = per-scale global gain, `curvelet_match` = per-wedge global gain; μ → ∞ returns the model (`tests/test_invariance.py`) |
| gate (13.3) | effective gain 1 for identity, recovers a known 0.8 × e^{i25°}; verdict criteria (`tests/test_gate.py`) |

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
- Ventosa, S., S. Le Roy, I. Huard, A. Pica, H. Rabeson, P. Ricarte, and L. Duval,
  2012, Adaptive multiple subtraction with wavelet-based complex unary Wiener filters:
  Geophysics, 77(6), V183–V192, doi:10.1190/geo2011-0318.1; arXiv:1108.4674.
  (Checked online on 2026-10-07; section 11.)
- Herrmann, F.J., U. Böniger, and D.J. Verschuur, 2007, Non-linear primary-multiple
  separation with directional curvelet frames: Geophysical Journal International, 170(2),
  781–799. (Section 12; volume and pages checked online on 2026-10-07, issue from memory.)
- Wang, D., R. Saab, Ö. Yilmaz, and F.J. Herrmann, 2008, Bayesian wavefield separation by
  transform-domain sparsity promotion: Geophysics, 73(5). (Section 12; year and volume
  checked online on 2026-10-07; issue and pages not confirmed.)
- Neelamani, R., A. Baumstein, and W.S. Ross, 2010, Adaptive subtraction using
  complex-valued curvelet transforms: Geophysics, 75(4), V51–V60. (Section 12; volume and
  pages 51–60 checked online on 2026-10-07; issue and the V prefix from memory.)
- Candès, E., L. Demanet, D. Donoho, and L. Ying, 2006, Fast discrete curvelet
  transforms: Multiscale Modeling and Simulation, 5(3), 861–899. (FDCT / CurveLab; from
  memory.)
- Beck, A., and M. Teboulle, 2009, A fast iterative shrinkage-thresholding algorithm for
  linear inverse problems: SIAM Journal on Imaging Sciences, 2(1), 183–202. (FISTA.) The
  monotone variant (MFISTA) is in Beck & Teboulle, 2009, IEEE Transactions on Image
  Processing, 18(11), 2419–2434. (Section 12.5; both from memory.)

## 11. Complex wavelet unary Wiener matching (`wavelet_unary_wiener`)

Implemented in `srme/adapt/transforms.py` (`LogGaborFrame`) and
`srme/adapt/steps/wavelet.py`; checks in section 9. The step
contract is the one of every adapt step: inputs D (data) and M (current multiple model)
for one gather [trace x, time t], output $M_\text{matched}$ and $P_\text{est} = D - M_\text{matched}$.

### 11.1 Transform: analytic log-Gabor tight frame along time

Traces are transformed one by one (no lateral operator). Time is zero-padded to
$N$ samples (11.4); $f_k = k/(N\Delta t)$, $k = 0 \dots N-1$, with the numpy sign of
section 1.

**Scales.** $V$ voices per octave between $f_\text{lo}$ and $f_\text{hi}$
(defaults 3 and 60 Hz, $V = 4$):

$$f_s = f_\text{hi}\, 2^{-s/V}, \quad s = 0 \dots S-1, \quad S = 1 + \lfloor V \log_2(f_\text{hi}/f_\text{lo}) \rfloor .$$

**Raw windows, Gaussian in log-frequency** (width σ in octaves, default $\sigma = 1/V$),
defined for $f \ge 0$ only:

$$G_s(f) = \exp\!\Big(-\frac{\log_2^2(f/f_s)}{2\sigma^2}\Big),\qquad
G_L^2(f) = \sum_{n \ge 1} G^2_{f_{S-1}2^{-n/V}}(f),\qquad
G_H^2(f) = \sum_{n \ge 1} G^2_{f_0 2^{n/V}}(f) .$$

The residuals continue the same log lattice of Gaussians outside the band:
- the low-pass $G_L$ sums the virtual scales below the band, down to a quarter of the
  frequency step; $G_L(0)$ is set to its plateau value;
- the high-pass $G_H$ sums those above it, up to 4× Nyquist.

Both are $C^\infty$ with flat plateaus. A first draft used half-Gaussian plateaus
(constant beyond one voice); their kink at the band edge passed into the neighbouring
scales through the normalisation and gave slowly decaying time tails (wrap error 2·10⁻⁴
at 3 Hz, against 7·10⁻⁷ now; scratch check). $G_s(0) = 0$ for the band scales, so DC
lives in $G_L$ only.

**Normalisation (Parseval).** With $Q(f) = G_L^2 + \sum_s G_s^2 + G_H^2 > 0$ for all
$f \ge 0$ (since $G_L(0) = 1$, $G_H(f_\text{Nyq}) = 1$):

$$\Psi_k(f) = G_k(f) / \sqrt{Q(f)}, \quad k \in \{L, 0 \dots S-1, H\}, \qquad \sum_k \Psi_k^2(f) = 1 \ \ \forall f \ge 0 .$$

Because the lattice continues outside the band, $Q$ is almost constant everywhere when
$\sigma \ge 1/V$: ripple 0.02 % for $\sigma = 1/V$ (18 scales, 3–60 Hz, $V = 4$). With
$\sigma = 0.5/V$ the Gaussians barely overlap (ripple 41 % in the first draft). The ripple is
reported in the step diagnostics, and the configuration check rejects σ < 0.75/V, so each $\Psi_s$ stays Gaussian in log-frequency up
to that ripple. This normalisation makes the frame tight. It is a log-Gabor frame, not
the Morlet frame of Ventosa et al., which is Gaussian in linear frequency (11.6).

**Analysis** (complex coefficients, analytic: no negative frequencies):

$$W_k(t) = \mathcal F^{-1}\big[\sqrt{h(f)}\,\Psi_k(f)\,X(f)\,\mathbb 1[f \ge 0]\big](t),
\qquad h(f) = \begin{cases} 1 & f = 0 \text{ or } f = f_\text{Nyq} \\ 2 & 0 < f < f_\text{Nyq}\end{cases}$$

(on the FFT grid: bins $k = 0 \dots \lfloor N/2 \rfloor$ kept, the others set to 0).

**Parseval.** For a real $x$, $\|x\|^2 = \frac1N \sum_{f \ge 0} h(f)|X(f)|^2$, hence

$$\sum_k \|W_k\|^2 = \tfrac1N \sum_{f\ge 0} h\,|X|^2 \sum_k \Psi_k^2 = \|x\|^2 .$$

**Synthesis = adjoint** (for the real inner product $\langle u, v\rangle = \mathrm{Re}\sum u^* v$
on coefficients and the usual one on real traces):

$$x = \mathrm{Re} \sum_k \mathcal F^{-1}\big[\sqrt{h(f)}\,\Psi_k(f)\,\mathcal F[W_k](f)\,\mathbb 1[f \ge 0]\big] .$$

Check: substituting the analysis gives $\mathrm{Re}\,\mathcal F^{-1}[h X \mathbb 1_{f\ge0}]$,
which is the real part of the analytic signal of $x$, i.e. $x$ exactly.

*Relation to "2 Re of the sum over scales".* With unscaled coefficients
$\tilde W_k = \mathcal F^{-1}[\Psi_k X \mathbb 1_{f>0}]$ (plus the DC and Nyquist bins), the
synthesis is $2\,\mathrm{Re}\sum_k$ (·) and $\sum\|\tilde W_k\|^2 = \|x\|^2/2$. The $\sqrt h$
form above is the same frame scaled by $\sqrt 2$, chosen so that analysis is an
isometry and synthesis is exactly its adjoint (dot-product test with ratio 1).

### 11.2 Complex unary Wiener filter

For each band scale $s$ and each sample $(t, x)$, one complex coefficient fitted over a
local window $\Omega_s(t, x)$:

$$a_s(t,x) = \frac{N_s(t,x) + \mu_s(t,x)}{E_s(t,x) + \mu_s(t,x)},\qquad
N_s = \sum_{\Omega_s} w\, W^D_s\, \overline{W^M_s}, \qquad
E_s = \sum_{\Omega_s} w\, |W^M_s|^2, \qquad
\mu_s = \mu_\text{rel} \sum_{\Omega_s} w\, |W^D_s|^2 .$$

It minimises $\sum_{\Omega_s} w\,|W^D_s - a\,W^M_s|^2 + \mu_s |a - 1|^2$: a ridge toward
$a = 1$, i.e. toward the incoming model unchanged (section 13).
- **Weights:** $w = w_t \otimes w_x$ (Hann, or uniform with `taper: box`). Over $n_x$
  traces (default 9) and a time window per scale: either $T_s = n_\text{per}/f_s$, or, by
  default, the window giving at least `min_dof_ratio` = 30 independent samples per free
  parameter (13.2).
- **Sliding sums:** $N_s$, $E_s$ and $\mu_s$ are separable sliding weighted sums
  (convolutions), so $a_s$ is defined at every sample and varies smoothly. No
  overlap-add is needed.
- **Why μ is relative to the data:** where the model is weak compared with the data
  ($E_s \ll \mu_s$), $a_s \to 1$ instead of being amplified to fit primaries. The
  earlier ε relative to the model energy was scale-invariant and let $|a|$ reach 7–37
  (99th percentile) on Marmousi (DESIGN.md). Default $\mu_\text{rel} = 1$; an optional
  `max_gain` caps $|a_s|$.

Limits (tested):
- $\mu \to 0$, $D = c\,M$: $a_s = c$ wherever $E_s > 0$, so the multiples are fully removed.
- $D = c\,M$, any $\mu_\text{rel} = r$: $a_s = (c + c^2 r)/(1 + c^2 r)$ exactly.
- $\mu_\text{rel} \to \infty$: $a_s \to 1$, so the model is passed through unchanged.
- One window covering the gather (`taper: box`, windows ≥ 2× the gather): $a_s$ is one
  global complex gain per scale (invariance test).

$|a_s|$ is the amplitude correction and $\arg a_s$ the phase correction at scale $s$. A
phase φ at centre frequency $f_s$ is equivalent to a delay $-\varphi/(2\pi f_s)$ inside that
narrow band.

**Options**, applied in this order:
1. **Gain cap / clipping** of $|a_s|$ (`max_gain`, or `gain_clip` $[g_\text{lo}, g_\text{hi}]$), keeping the phase.
2. **Phase limit** $|\arg a_s| \le \varphi_\text{max}$, keeping $|a_s|$.
3. **Extra smoothing** of $a_s$: a complex moving average over $m_t$ windows
   $T_s$ × $m_x$ traces.
4. **Scale disable list:** $a_s \equiv 1$ (the model passes unchanged at that scale).
5. **Residual bands $L, H$:** not adapted by default ($a \equiv 1$); optionally adapted
   like a band scale.

Band limits: scales are built only between $f_\text{lo}$ and $f_\text{hi}$, and the generic
chain `band` option still applies. Gather domain: any; the runner sorts the gathers.

### 11.3 Matching and subtraction

$$W^{M}_{\text{matched},k}(t,x) = a_k(t,x)\, W^M_k(t,x), \qquad
M_\text{matched} = \text{synthesis}\big(W^M_\text{matched}\big), \qquad P_\text{est} = D - M_\text{matched} .$$

If $a \equiv 1$, then $M_\text{matched} = M$ exactly (tight frame). If $a$ is the same
constant $c$ in every band, including L and H, then $M_\text{matched} = \mathrm{Re}(c\,\mathcal A M)$,
where $\mathcal A M$ is the analytic signal. That is a constant-phase rotation and scaling,
which a short real time-domain filter can only approximate: the Hilbert kernel decays
like $1/t$.

### 11.4 Padding and trace ends

Each trace is zero-padded at the end to $N = \text{next\_fast\_len}(N_s + 2P)$, where
$P = \lceil c_P\,\sigma_t(f_{S-1})/\Delta t \rceil$ and $\sigma_t$ is the time half-width
of the lowest-frequency window. For a log-Gaussian, $\sigma_t \approx 1/(2\pi f_s \sigma \ln 2)$.
Measured with σ = 1/V, as the in-record coefficient error of a spike at the last
sample against a reference padded 60 $\sigma_t$:
- **Band scales:** below $10^{-5}$ at $4\sigma_t$ and below $10^{-6}$ at $6\sigma_t$.
  The default is $c_P = 6$, about 1.75 s at 3 Hz.
- **Residuals:** the low-pass and high-pass residuals stay at 4.5·10⁻² and 3·10⁻³
  whatever the padding. Their analytic spectrum is nonzero at DC or Nyquist, and the
  one-sided mask jumps there, which gives a $1/t$ (Hilbert-type) tail that no finite
  padding removes.
- **Consequence:** the residuals are not adapted by default (a ≡ 1, exact). With
  `adapt_residuals: true`, their matching is approximate within about one record
  length of the trace ends; this is documented in the step.

Consequences and how they are handled:
- **Reconstruction is exact** on the record for any $P$, because the frame is tight on
  the padded grid. Padding only matters once coefficients are modified.
- **Estimation** ($N_s$, $E_s$) uses only coefficient samples inside the record. The
  time window is truncated at the trace ends and renormalised: it is weighted by
  $w_t$ restricted to the record.
- **Beyond the record**, $a_k$ is held constant at its value at the nearest record
  sample, so the coefficient tails that leak outside the record are scaled consistently.
- **Trace-end test:** spikes at the first and last samples reconstruct exactly. Their
  band-scale coefficients inside the record match a 60 $\sigma_t$-padded reference to
  $10^{-5}$, which shows there is no wrap-around.

### 11.5 Diagnostics

The full field of $a_s(t,x)$ is too large to keep for a production line: about 18
scales × 120 traces × 876 samples × 2 floats per gather, roughly 6 GB for 400 shot
gathers. So the stored diagnostics are:
- $|a_s|$ and $\arg a_s$ decimated in time (every $T_s/2$, so the sampling follows the
  scale) and in space (every $\lceil n_x/2 \rceil$ traces);
- per-scale summaries: median and 5/95 % of $|a|$ and of $\arg a$, weighted by $E_s$;
  the fraction of samples clipped; the energy removed per scale;
- the ripple of $Q$.

A `diag_full: true` option stores the whole field for small tests.

### 11.6 Differences from Ventosa et al. (2012)

The paper uses a complex Morlet frame, Gaussian in linear frequency
($\omega_0 = \pi\sqrt{2/\ln 2}$), with 4 octaves × 4 voices. That frame is not tight:
synthesis uses the dual frame. Filters are estimated trace by trace in rectangular
windows of fixed length (0.636 s). Before estimating the unary coefficient, an integer
delay (within ±12 ms) is chosen by maximum normalised cross-correlation. This
implementation differs:
1. **Tight log-Gabor frame:** synthesis is the adjoint, Parseval holds exactly, and
   there is no dual frame to compute.
2. **Windows:** Hann windows proportional to the scale, over several traces, with one
   coefficient per sample instead of one per block.
3. **Regularisation:** a ridge toward $a = 1$, relative to the local data energy (13.1).
4. **Integer-delay search (`max_lag`, default 0 = off).** Off by default because a delay
   is a phase only inside one narrow band: at 60 Hz, ±12 ms is ±0.7 period, more than a
   unary phase represents. When on, for each band scale and each integer lag
   $l \in [-L, L]$, $L = \text{round}(\text{max\_lag}/\Delta t)$, the model coefficients
   are shifted, $W^M_s(t - l)$, which is exact for a shift-invariant undecimated frame.
   $N_s^{(l)}$, $E_s^{(l)}$ and $a_s^{(l)}$ are computed as in 11.2. At each sample the
   lag with the largest normalised correlation $|N_s^{(l)}|/\sqrt{E_s^{(l)}}$ is chosen;
   ties go to the smallest $|l|$. A hard per-sample choice would make the matched model
   jump where the choice changes. Instead, the indicators $\mathbb 1[l^* = l]$ are
   smoothed with the same window $w$ (renormalised), which gives weights
   $c_l(t, x) \ge 0$ with $\sum_l c_l = 1$:

   $$W^M_{\text{matched},s}(t, x) = \sum_l c_l(t, x)\, a_s^{(l)}(t, x)\, W^M_s(t - l, x) .$$

   With $L = 0$ this is exactly 11.3. The diagnostics report the effective lag
   $\sum_l c_l\, l$.

## 12. Curvelet-domain matching and separation (`curvelet_match`, `curvelet_separation`)

Implemented in `srme/adapt/transforms.py` (`Frame2D`, `WedgeFrame`) and
`srme/adapt/steps/curvelet.py`; tests in `tests/test_curvelet.py`. This replaces the first
`curvelet_separation` (real frame, whole gathers, block-coordinate solver, η form).

### 12.1 Transform interface

The steps use an abstract 2D frame $\mathcal C$ acting on a patch $x$ [traces × samples]:
- `analysis(x)` returns the coefficients $c = \mathcal C x$;
- `synthesis(c)` returns $\mathcal C^T c$, the adjoint;
- `layout` gives, for each coefficient block (wedge) $k$: its scale $j_k$, its angle
  index $l_k$, its centre orientation $\theta_k$ (dip), its radial centre $r_k$ (normalised
  wavenumber), and whether it is complex.

Required of every backend, and tested: tight frame, $\mathcal C^T\mathcal C = I$ (perfect
reconstruction), $\|\mathcal C x\|^2 = \|x\|^2$, and the dot-product test
$\mathrm{Re}\langle \mathcal C x, c\rangle = \langle x, \mathcal C^T c\rangle$.

Backends:
- **`wedge`** (default): the NumPy wedge frame already in `transforms.py`, extended with a
  complex mode (12.2).
- **`fdct`** (optional): an adapter to CurveLab's FDCT via wrapping, through `curvelops`.
  It is a tight frame with real or complex coefficients (Candès et al. 2006), decimated:
  redundancy about 2.8 for real and 7 for complex in 2D (from memory, to be checked if
  installed).

### 12.2 The wedge frame, real and complex

Notation: $(k_x, k_t)$ are normalised wavenumbers on the padded patch grid ($n_x \times
n_t$, padded by `pad` = 1.25 in each direction to soften circular wrap), with $|k| \le 1$
at Nyquist; $r = |k|$ and $\theta = \operatorname{atan2}(k_x, k_t) \bmod \pi$.

Windows (tests in `test_adapt_chain.py` and `test_curvelet.py`):
- radial: $R_j(r)$, a cos²/sin² partition in $\log_2 r$, centres $0.7 \cdot 2^{j - J + 1}$;
- angular: $A_{j,l}(\theta)$, a cos² partition with $n_j$ orientations at scale $j$,
  $n_j = n_\text{ang}\,2^{\lfloor (j-1)/2 \rfloor}$, and an isotropic coarsest scale;
- combined: $W_k = \sqrt{R_j A_{j,l}}$, with $\sum_k W_k^2 = 1$ and $W_k(-k) = W_k(k)$.
- even padded time length: in the time-Nyquist column, $(k_x, \text{Nyq})$ and
  $(-k_x, \text{Nyq})$ are the same sample of a real signal. The squared windows are
  averaged over each such pair, so the real inverse FFT stays exact. Without this the real
  frame lost up to 11 % (fixed in commit d7cce8b).

**Real mode** (existing): $c_k = \mathcal F_2^{-1}[W_k X]$, which is real.

**Complex mode** (new; needed by `curvelet_match`, whose gains are fitted on smooth
envelopes as in Neelamani et al. 2010). It keeps only the half-plane $k_t \ge 0$, exactly
like the 1D analytic frame of 11.1:

$$c_k = \mathcal F_2^{-1}\big[\sqrt{h_2}\, W_k\, X\, \mathbb 1[k_t \ge 0]\big], \qquad
h_2 = \begin{cases} 1 & k_t = 0 \text{ or } k_t = k_{t,\text{Nyq}} \\ 2 & \text{otherwise}\end{cases}$$

$$\mathcal C^T c = \mathrm{Re}\sum_k \mathcal F_2^{-1}\big[\sqrt{h_2}\, W_k\, \mathcal F_2[c_k]\, \mathbb 1[k_t \ge 0]\big] .$$

Why it is tight: for real $x$, $|X(-k)| = |X(k)|$, so the half-plane with weights $h_2$
counts every spectral sample exactly once, giving $\sum_k \|c_k\|^2 = \|x\|^2$. The
reconstruction is $\mathrm{Re}\,\mathcal F_2^{-1}[h_2 X \mathbb 1_{k_t \ge 0}] = x$.

Each $c_k$ is analytic along time: $|c_k|$ is a smooth envelope and $\arg c_k$ is a local
phase. Limitation: the wedges whose orientation contains the $k_t = 0$ axis (events
dipping at the aliasing limit, $\theta \approx \pi/2$) straddle the half-plane edge, so
their envelope is not smooth. Real seismic energy rarely sits there; those wedges can be
excluded with `angles`.

### 12.3 Patches

Gathers are cut into patches of `patch` = $[n_x, n_t]$ (traces, samples; default
[64, 256]) with overlap `overlap` (default 0.5), using the partition-of-unity tapers of
`patches.py`. Each patch is processed with the raw (untapered) data and blended as
$y = \sum_p \rho_p\, y_p$, where $\sum_p \rho_p = 1$. With an identity operator
($g \equiv 1$, or zero threshold) the result is exact. A gather smaller than one patch
is a single patch.

### 12.4 `curvelet_match` (linear)

For each wedge $k$ and each coefficient position $(x, t)$ of the patch:

$$g_k(x,t) = \frac{S_k\big[C_D\, \overline{C_M}\big] + \mu_k}{S_k\big[|C_M|^2\big] + \mu_k},
\qquad \mu_k = \mu_\text{rel}\, S_k\big[|C_D|^2\big] \quad (\text{default } \mu_\text{rel} = 1),$$

$$M_\text{matched} = \mathcal C^T\big(g \cdot \mathcal C M\big), \qquad P_\text{est} = D - M_\text{matched}$$

(the patch blend of 12.3 applies to $M_\text{matched}$). Terms:
- $C_D = (\mathcal C D)_k$ and $C_M = (\mathcal C M)_k$.
- $S_k$ is a separable Hann-weighted (or `taper: box` uniform) moving average over $n_w$
  dominant wavelengths of the wedge, $L_k = n_w \cdot 2/r_k$ samples along both axes
  (default $n_w = 10$), or sized by `min_dof_ratio` (13.2). It is clipped to the patch and
  renormalised at the patch edges, as in 11.2.
- `neighbours_angle` (default 0) additionally averages numerator and denominator over
  ±that many adjacent angles of the same scale. This is the "group" of Neelamani et al.:
  the gain varies smoothly with dip.
- Complex frame (default): $g$ corrects amplitude and local phase per dip. Real frame,
  or `gain: real`: $g = \mathrm{Re}(\cdot)$ is an amplitude-only correction.

Options:
- gain clip on $|g|$;
- phase limit;
- `scales` / `angles`: the subsets to adapt; the others keep $g = 1$;
- `adapt_coarse` (default true): whether to adapt the isotropic coarsest scale. It
  holds the lowest frequencies (0–5 Hz with 5 scales at 4 ms). Leaving it out leaves the
  low-frequency multiples in the primaries, which roughly doubled the error in the first
  measurements.

Defaults, from the measurements in DESIGN.md: 5 scales, smoothing over
$n_w = 10$ wavelengths, pooling over ±1 adjacent angle. With 3 wavelengths and no
pooling, the gains are local enough to fit the primaries as well (primary error 0.415
against 0.231 on the directional synthetic).

Limits (tested):
- $\mu \to 0$ with $D = cM$ gives $g = c$;
- $\mu_\text{rel} \to \infty$ gives $g \to 1$ (model unchanged);
- $g \equiv 1$ gives $M_\text{matched} = M$ exactly;
- one patch covering the gather, a box window covering the plane and no angle pooling
  give one global complex gain per (scale, angle) (invariance test).

### 12.5 `curvelet_separation` (non-linear)

**`mode: threshold`** (Herrmann, Böniger & Verschuur 2007):

$$x_1 = T_{\lambda_j |\mathcal C M|}\big(\mathcal C D\big), \qquad P_\text{est} = \mathcal C^T x_1, \qquad M_\text{matched} = D - P_\text{est} .$$

- $T$ is a hard (default, $\lambda = 1.5$), soft or debiased threshold, coefficient by
  coefficient. Hard thresholding needs $\lambda > 1$: at $\lambda = 1$ a pure-multiple
  coefficient has $|\mathcal C D| = |\mathcal C M|$, so whether it is kept is decided by
  rounding.
- Soft is biased: it shrinks every kept coefficient by $\lambda|\mathcal C M|$. With the
  true multiples as model on Marmousi it removed a third of the primary energy
  (E/gh 0.68), against 0.91 for hard thresholding.
- `debiased`: on the hard support $S = \{|\mathcal C D| > \lambda|\mathcal C M|\}$,
  $\min_x \|\mathcal C^T(S x) - D\|^2$ by CG from the hard coefficients. On a redundant
  frame this drifts back toward D, multiples included: the kept coefficients can
  represent what the dropped ones held. Measured worse than hard (primary error 0.805
  against 0.171 on the directional synthetic; 0.545 against 0.211 with the true model on
  Marmousi). It is kept as an option, not recommended. Keeping $\mathcal C D$ on the
  support, i.e. coefficient-wise debiasing, is exactly the hard threshold.
- For complex coefficients: soft is $T_\tau(c) = c\,\max(1 - \tau/|c|, 0)$, which keeps the
  phase; hard is $c\,\mathbb 1[|c| > \tau]$.
- $\lambda_j$ is a scalar or a list per scale.
- Wedges outside `scales` / `angles` are passed through as primaries.

**`mode: bayesian`** (Wang, Saab, Yilmaz & Herrmann 2008, with a multiple-fidelity weight μ):

$$\min_{x_1, x_2}\ \lambda_1\|x_1\|_{1,w_1} + \lambda_2\|x_2\|_{1,w_2}
+ \|\mathcal C^T(x_1 + x_2) - D\|_2^2 + \mu\,\|\mathcal C^T x_2 - M\|_2^2 .$$

- $\mu = 0$ is the form in the task.
- $\mu = 1/\eta$, with the λ's divided by η, is Wang et al.'s form, which is what the
  current code solves (η = 1).
- μ > 0 keeps $x_2$ close to the prediction, which stabilises the split when the weights
  are poor.

The algorithm is monotone FISTA (Beck & Teboulle 2009) on $z = (x_1, x_2)$. The
gradient of the smooth part,

$$\nabla_1 f = 2\,\mathcal C\big(\mathcal C^T(x_1+x_2) - D\big),\qquad
\nabla_2 f = \nabla_1 f + 2\mu\,\mathcal C\big(\mathcal C^T x_2 - M\big),$$

is Lipschitz with $L = 2 + \mu + \sqrt{\mu^2 + 4}$: since $\|\mathcal C^T\| = 1$, $L$ is
the largest eigenvalue of $2\begin{pmatrix}1 & 1\\ 1 & 1+\mu\end{pmatrix}$. One step:
1. $z = T_{\lambda w / L}\big(y - \nabla f(y)/L\big)$, blockwise;
2. $t_{k+1} = \tfrac12\big(1 + \sqrt{1 + 4t_k^2}\big)$;
3. keep $z$ only if it does not increase the objective (the monotone variant), and
   extrapolate $y$ accordingly.

Momentum restarts when the weights are recomputed. Initial values:
$x_1 = \mathcal C(D - M)$ and $x_2 = \mathcal C M$. Measured on one patch with the same
objective: FISTA reaches in 20 iterations the value plain ISTA reaches in 50 (60.5
against 61.5), and in 10 iterations what ISTA reaches in 20.

**Defaults:** μ = 0 (your form), λ₁ = λ₂ = 0.2 and 20 iterations.
- **Why μ = 0:** μ = 1 (Wang et al.) pulls $x_2$ toward the prediction, which is
  wrong by definition here. It doubled the primary error (0.53–0.59 against 0.23–0.27)
  on the directional synthetic.
- **λ:** in this mode it is a penalty weight, not a threshold ratio. λ = 1 shrinks
  both components heavily. With the threshold mode's natural value λ = 1, `lambda1`
  and `lambda2` default to *unset* and resolve per mode (1.0 for threshold, 0.2 here).

Weights: $w_1 = \max(|\mathcal C M_\text{cur}|, \epsilon)$ and
$w_2 = \max(|\mathcal C P_\text{cur}|, \epsilon)$, with $\epsilon$ = `eps` × max $|\mathcal C D|$.
Initially $M_\text{cur} = M$ and $P_\text{cur} = D - M$. With `reweight` = n > 0, they are
recomputed every n iterations from the current $\mathcal C^T x_2$ and $\mathcal C^T x_1$.

Stopping and reporting:
- iterations stop at `iters` (cap, default 20) or when an accepted step changes the
  objective by less than `tol` (default 1e-4) relative. A rejected monotone-FISTA step
  repeats the objective and does not count as convergence;
- the diagnostics report the objective history, the iterations used and a convergence flag;
- the objective never increases (monotone variant); the tests check this.

Output: `multiples` (default) gives $M_\text{matched} = \mathcal C^T x_2$, so the
unexplained residual goes to the primaries. `primaries` gives $D - \mathcal C^T x_1$.

### 12.6 Differences from the references

- **Transform:** FDCT via wrapping is decimated and much less redundant. The wedge frame
  is undecimated: 33 wedges for 4 scales × 8 angles, twice that in memory when complex.
  That is why gathers are processed in patches.
- **Grouping:** Neelamani et al. smooth gains over curvelet neighbourhoods in the
  decimated layout. Here coefficients sit on the patch grid, so the neighbourhood is a
  scale-proportional window, optionally extended over adjacent angles.
- **Thresholds:** Herrmann et al. (2007) threshold with a matched prediction; in this
  flow the model passed to the step is the previous step's matched multiples (the
  chain's job).
- **Objective:** Wang et al. (2008) include the multiple-fidelity term with weight
  1 (η form); μ generalises it, default 0 (above).
- **Cost:** the bayesian mode is 30–100 times slower than the threshold mode (7.6 s
  against 0.2 s for a 64 × 512 gather at 20 iterations) and gave no better primaries on
  the synthetics. It stays optional.

## 13. Regularisation toward the model, window sizing, the do-no-harm gate, `l1_match`

### 13.1 Ridge toward the incoming model
Every linear adaptive step can be regularised toward "change nothing", with a weight
relative to the local energy of the **data**:

- **unary gains** (wavelet 11.2, `curvelet_match` 12.4): $a = (\langle D,M\rangle + \mu)/(\langle M,M\rangle + \mu)$,
  with $\mu = \mu_\text{rel}\langle D,D\rangle$ over the same window. This minimises
  $\langle|D - aM|^2\rangle + \mu|a-1|^2$.
- **filters** (`l2_local`, `l2_global`, `l1_match`):
  $\min_f \sum w^2 (d - f*m)^2 + \lambda\|f\|^2 + \mu\|f - \delta\|^2$, with δ the identity on the
  first regressor (lag 0 = 1) and $\mu = \mu_\text{rel}\sum_W w^2 d^2$. The normal equations
  become $(R + \lambda I + \mu I) f = c + \mu\delta$; IRLS keeps the same prior.

Least squares alone is scale-invariant: where the model is weak and the data strong (for
example, primaries with little multiple energy), it amplifies the model to fit the
primaries. On Marmousi, filter gains reached 13–16 in windows where the model held
0.3–0.6 % of the data energy (DESIGN.md). The ridge bounds this by the data/model
energy ratio. As $\mu_\text{rel} \to \infty$ every step returns its input model (tested).

### 13.2 Window size from degrees of freedom
`min_dof_ratio` r sets the window so that

$$\frac{\text{independent samples}}{\text{free parameters}} \ge r .$$

| step | independent samples | free parameters |
|---|---|---|
| wavelet, band s | $B_s\, T_\text{eff}\, n_{x,\text{eff}}$ (complex) | 1 complex gain |
| `curvelet_match`, wedge k | $A_k\, L_{x,\text{eff}} L_{t,\text{eff}}$ × the pooled wedges | 1 complex gain |
| `l2_local` | $2 B T_\text{eff} n_{x,\text{eff}}$ (real) | $n_\text{reg}(2L+1)$ |

- $B_s = \int \Psi_s^2\, df$ is the band's equivalent bandwidth.
- $A_k$ is the wedge's share of the half-plane.
- For `l2_local`, B is the data's equivalent bandwidth $(\sum P)^2/\sum P^2\,\Delta f$, unless
  given as `bandwidth_hz`.
- $T_\text{eff}$ and $n_\text{eff}$ are effective window lengths $(\sum w)^2/\sum w^2$:
  2/3 of the length for Hann, the full length for a box.

Windows that cannot reach r within the gather are capped and flagged (`dof_capped`). The
windows used and the achieved ratios are in the step diagnostics. Default r = 30 for the
wavelet step.

### 13.3 The do-no-harm gate (`srme/adapt/gate.py`, QC)
Each chain step is rerun with the TRUE multiples as its model, where the answer is
already exact, on a few gathers of its domain. Zones are evaluated with `outside: model`.
The step passes when:
- residual ≤ input + 0.05;
- E(demult)/E(gh) ≥ 0.96 (reported as not applicable when the primaries carry under
  0.1 % of the multiple energy below the mute);
- the median effective gain $|g|$ is within 0.05 of 1;
- the median phase is within 5°.

The effective gain is step-agnostic:
$g = \langle A(\text{matched})\overline{A(M)}\rangle_w / \langle|A(M)|^2\rangle_w$, with A the
analytic signal and a 0.25 s × 9-trace Hann window, reported as model-energy-weighted
percentiles. It runs in the QC stage when `mult` and `gh` exist (`qc.gate`), and failing
steps are flagged in the report.

### 13.4 `l1_match`
Hybrid L1/L2 matching by IRLS (the L1 option of `l2_local`, Guitton & Verschuur 2004),
with `scope: global` (one filter per gather, uniform weights) or `local` (the windows of
`l2_local`). Global equals local with one covering window and `taper: none` (tested).
Large residuals, such as primaries the model cannot explain, are down-weighted, so the
fit follows the multiples. On Marmousi, with the true model, it is the only filter step
that passes the gate (13.3; DESIGN.md).

