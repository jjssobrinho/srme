"""Curvelet-domain steps (docs/THEORY.md section 12), on 2D patches of the gather
blended with partition-of-unity tapers, in the wedge frame of
:mod:`srme.adapt.transforms` (real or complex, tight).

``curvelet_match`` (linear; after Neelamani, Baumstein & Ross 2010): one gain per
wedge and coefficient position,

    g_k = (S_k[C_D conj(C_M)] + mu) / (S_k[|C_M|^2] + mu),   mu = mu_rel S_k[|C_D|^2],

S_k a Hann-weighted average over ``n_wavelengths`` dominant wavelengths of the
wedge (optionally pooled over +-``neighbours_angle`` adjacent angles);
M_matched = C^T (g C M).

``curvelet_separation`` (non-linear):
* ``mode: threshold`` (Herrmann, Boeniger & Verschuur 2007): primaries
  x1 = T_{lambda_j |C M|}(C D), M_matched = D - C^T x1. ``hard`` (default, lambda 1.5)
  keeps or drops coefficients; ``soft`` shrinks them (biased: it removed a third of the
  primary energy with the true model on Marmousi); ``debiased`` keeps the hard support
  and refits it by least squares (CG);
* ``mode: bayesian`` (Wang, Saab, Yilmaz & Herrmann 2008, multiple-fidelity weight mu):

    min lambda1 ||x1||_{1,w1} + lambda2 ||x2||_{1,w2} + ||C^T(x1 + x2) - D||^2 + mu ||C^T x2 - M||^2

  by monotone FISTA on (x1, x2), w1 = |C M_cur|, w2 = |C P_cur| (recomputed every
  ``reweight`` iterations if > 0), stopped at ``iters`` or when the relative
  objective change < ``tol``; output ``multiples`` (C^T x2, default) or
  ``primaries`` (D - C^T x1).

Wedges outside ``scales`` / ``angles`` are not adapted: gain 1 (match), all to the
primaries (separation). ``angles`` = [lo, hi] degrees on the wedge dip (0 = flat,
+-45 = one sample per trace on the normalised grid); the isotropic coarsest scale is
processed unless ``adapt_coarse: false`` (it holds the lowest frequencies:
leaving it out leaves the low-frequency multiples in the primaries).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ...units import unit
from .. import patches as pat
from ..safeguards import WindowAverage, odd_length
from ..transforms import WedgeFrame
from . import register


@lru_cache(maxsize=8)
def frame(shape, nscales: int, nangles: int, complex_: bool) -> WedgeFrame:
    return WedgeFrame(shape, nscales, nangles, complex_=complex_)


def _check_frame(p) -> None:
    if len(p.patch) != 2 or min(p.patch) < 4:
        raise ValueError("patch must be [traces, samples], each >= 4")
    if not 0 <= p.overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    if p.nscales < 2 or p.nangles < 2:
        raise ValueError("nscales >= 2 and nangles >= 2 required")
    if p.scales is not None and any(not 0 <= j < p.nscales for j in p.scales):
        raise ValueError(f"scales must be in 0..{p.nscales - 1}")
    if p.angles is not None and (len(p.angles) != 2 or not -90 <= p.angles[0] < p.angles[1] <= 90):
        raise ValueError("angles must be [lo, hi] degrees with -90 <= lo < hi <= 90")


def selected(fr: WedgeFrame, p) -> np.ndarray:
    """Bool per wedge: processed by the step."""
    sel = []
    for w in fr.layout:
        if w["scale"] == 0:
            sel.append(bool(p.adapt_coarse) and (p.scales is None or 0 in p.scales))
            continue
        ok = p.scales is None or w["scale"] in p.scales
        if p.angles is not None:
            ok = ok and p.angles[0] <= w["dip_deg"] <= p.angles[1]
        sel.append(ok)
    return np.array(sel)


def by_patches(D, M, p, fn):
    """Run ``fn(Dp, Mp, frame) -> (matched_p, diag_p)`` on every patch and blend.
    Returns (matched, list of patch diagnostics)."""
    ntr, nt = D.shape
    wx = pat.make(ntr, p.patch[0], p.overlap)
    wt = pat.make(nt, p.patch[1], p.overlap)
    fr = frame((int(wx.stops[0] - wx.starts[0]), int(wt.stops[0] - wt.starts[0])),
               p.nscales, p.nangles, bool(getattr(p, "complex", False)))
    pieces, diags = [], []
    for ix in range(len(wx)):
        row = []
        for it in range(len(wt)):
            m, d = fn(pat.extract(D, wx, wt, ix, it), pat.extract(M, wx, wt, ix, it), fr)
            row.append(m)
            diags.append(d)
        pieces.append(row)
    return pat.overlap_add(pieces, wx, wt, D.shape), diags, fr


def _layout_diag(fr: WedgeFrame) -> dict:
    return {"wedge_scale": np.array([w["scale"] for w in fr.layout]),
            "wedge_angle": np.array([w["angle"] for w in fr.layout]),
            "wedge_dip_deg": np.array([np.nan if w["dip_deg"] is None else w["dip_deg"]
                                       for w in fr.layout])}


# ================================================================ curvelet_match
@dataclass
class MatchParams:
    patch: list[int] = unit(("traces", "samples"), default_factory=lambda: [64, 256])  # [traces, samples]
    overlap: float = unit(None, 0.5)
    nscales: int = unit(None, 5)
    nangles: int = unit(None, 8)
    complex: bool = True             # complex (analytic) wedge frame
    gain: str = "complex"            # complex (amplitude + phase) | real (amplitude only)
    n_wavelengths: float = unit(None, 10.0)  # averaging window, in dominant wavelengths of the wedge
    neighbours_angle: int = unit(None, 1)  # pool the sums over +- this many adjacent angles
    taper: str = "hann"              # averaging window: hann | box (uniform)
    # minimum ratio of independent samples (wedge share of the f-k plane x effective window
    # area x pooled wedges) to free parameters (1 complex gain); None = n_wavelengths
    min_dof_ratio: float | None = unit(None, None)
    mu_rel: float = unit(None, 1.0)  # regularisation toward g = 1, relative to local data energy
    max_gain: float | None = unit(None, None)  # |g| <= max_gain (phase kept)
    gain_clip: list[float] | None = unit(None, None)
    max_phase: float | None = unit("deg", None)  # degrees
    scales: list[int] | None = unit(None, None)
    angles: list[float] | None = unit("deg", None)
    adapt_coarse: bool = True


def _check_match(p: MatchParams) -> None:
    _check_frame(p)
    if p.gain not in ("complex", "real"):
        raise ValueError("gain must be complex|real")
    if p.gain == "complex" and not p.complex:
        raise ValueError("gain: complex needs complex: true")
    if p.n_wavelengths <= 0 or p.neighbours_angle < 0:
        raise ValueError("n_wavelengths > 0 and neighbours_angle >= 0 required")
    if p.mu_rel < 0:
        raise ValueError("mu_rel must be >= 0")
    if p.max_gain is not None and p.max_gain <= 0:
        raise ValueError("max_gain must be > 0")
    if p.taper not in ("hann", "box"):
        raise ValueError("taper must be hann|box")
    if p.min_dof_ratio is not None and p.min_dof_ratio <= 0:
        raise ValueError("min_dof_ratio must be > 0")
    if p.gain_clip is not None and (len(p.gain_clip) != 2 or not 0 <= p.gain_clip[0] < p.gain_clip[1]):
        raise ValueError("gain_clip must be [lo, hi] with 0 <= lo < hi")
    if p.max_phase is not None and not 0 <= p.max_phase <= 180:
        raise ValueError("max_phase must be in [0, 180] degrees")


def _pool_angles(a: np.ndarray, fr: WedgeFrame, n: int) -> np.ndarray:
    """Sum of a[k'] over the wedges of the same scale within +-n angle indices (circular)."""
    if n == 0:
        return a
    out = a.copy()
    scales = np.array([w["scale"] for w in fr.layout])
    angles = np.array([w["angle"] for w in fr.layout])
    for j in set(scales[scales > 0]):
        idx = np.flatnonzero(scales == j)
        na = len(idx)
        for k in idx:
            nb = [idx[(angles[k] + s) % na] for s in range(-n, n + 1) if s != 0]
            out[k] = a[k] + a[nb].sum(axis=0)
    return out


def wedge_share(fr: WedgeFrame, k: int) -> float:
    """Fraction of the (k_t >= 0) f-k half-plane occupied by wedge k (sum of W_k^2)."""
    return float(np.sum(fr.windows[k] ** 2) / fr.windows[k].size)


def _eff(n: int, taper: str) -> float:
    if taper == "box":
        return float(n)
    from ..safeguards import hann
    w = hann(n)
    return float(w.sum() ** 2 / np.sum(w * w))


def match_window(fr: WedgeFrame, k: int, p: MatchParams) -> tuple[int, float]:
    """(window length in samples on both axes, achieved DOF ratio) for wedge k.
    Independent complex samples in an L x L window of a signal occupying a share A of
    the half-plane: ~ A x L_eff^2 (x the pooled wedges)."""
    pool = 1 + 2 * p.neighbours_angle if fr.layout[k]["scale"] > 0 else 1
    A = wedge_share(fr, k) * pool
    if p.min_dof_ratio is not None:
        leff = np.sqrt(p.min_dof_ratio / max(A, 1e-12))
        L = leff * 101 / _eff(101, p.taper)
    else:
        L = p.n_wavelengths * 2.0 / max(fr.layout[k]["r"], 0.05)
    L = odd_length(L, 3, 2 * max(fr.nx, fr.nt2) - 1)
    lx, lt = min(L, 2 * fr.nx - 1), min(L, 2 * fr.nt2 - 1)
    ratio = A * min(_eff(lx, p.taper), fr.nx) * min(_eff(lt, p.taper), fr.nt2)
    return L, float(ratio)


@register("curvelet_match", MatchParams, check=_check_match)
def curvelet_match(D, M, ctx, p: MatchParams):
    """One complex gain per curvelet wedge and position, smoothed locally (after Neelamani,
    Baumstein & Ross 2010)."""
    sums = {}

    def one(Dp, Mp, fr):
        sel = selected(fr, p)
        cD, cM = fr.analysis(Dp), fr.analysis(Mp)
        N = np.zeros(cM.shape, complex if fr.complex else float)
        E = np.zeros(cM.shape)
        Ed = np.zeros(cM.shape)
        for k in np.flatnonzero(sel):
            L, ratio = match_window(fr, k, p)
            sums.setdefault("win", {})[k] = (L, ratio)
            av = WindowAverage(cM.shape[1:], min(L, 2 * fr.nt2 - 1), min(L, 2 * fr.nx - 1), p.taper)
            N[k] = av(cD[k] * np.conj(cM[k]))
            E[k] = np.maximum(av(np.abs(cM[k]) ** 2), 0.0)
            if p.mu_rel > 0:
                Ed[k] = np.maximum(av(np.abs(cD[k]) ** 2), 0.0)
        N, E, Ed = (_pool_angles(x, fr, p.neighbours_angle) for x in (N, E, Ed))
        g = np.ones(cM.shape, N.dtype)
        for k in np.flatnonzero(sel):
            mu = p.mu_rel * Ed[k]
            den = E[k] + mu
            live = den > 1e-30 * max(den.max(), 1e-300)
            if not live.any():
                g[k] = 1.0 if p.mu_rel > 0 else 0.0
                continue
            # g = (<D, M> + mu) / (<M, M> + mu): mu pulls g toward 1 (model unchanged)
            gk = np.where(live, (N[k] + mu) / np.where(live, den, 1.0), 1.0 if p.mu_rel > 0 else 0.0)
            if p.gain == "real":
                gk = np.real(gk)
            if p.max_gain is not None:
                a = np.abs(gk)
                gk = np.where(a > p.max_gain, gk * p.max_gain / np.where(a > 0, a, 1.0), gk)
            if p.gain_clip is not None:
                a = np.abs(gk)
                gk = np.where(a > 0, gk * np.clip(a, *p.gain_clip) / np.where(a > 0, a, 1.0), 0.0)
            if p.max_phase is not None and np.iscomplexobj(gk):
                ph = np.clip(np.angle(gk), -np.deg2rad(p.max_phase), np.deg2rad(p.max_phase))
                gk = np.abs(gk) * np.exp(1j * ph)
            g[k] = gk
        w = np.abs(cM) ** 2
        s = sums.setdefault("acc", {"w": 0.0, "gw": 0.0, "pw": 0.0})
        s["w"] = s["w"] + w.sum(axis=(1, 2))
        s["gw"] = s["gw"] + (np.abs(g) * w).sum(axis=(1, 2))
        s["pw"] = s["pw"] + (np.angle(g) * w).sum(axis=(1, 2))
        return fr.synthesis(g * cM), {}

    matched, _, fr = by_patches(np.asarray(D, np.float64), np.asarray(M, np.float64), p, one)
    acc = sums["acc"]
    wsum = np.where(acc["w"] > 0, acc["w"], np.nan)
    sel = selected(fr, p)
    win = sums.get("win", {})
    return matched, {**_layout_diag(fr), "adapted": sel,
                     "gain_mean": (acc["gw"] / wsum).astype(np.float32),
                     "phase_mean_deg": np.rad2deg(acc["pw"] / wsum).astype(np.float32),
                     "energy_model": acc["w"].astype(np.float32),
                     "window_samples": np.array([win.get(k, (0, 0))[0] for k in range(fr.nwedges)]),
                     "dof_ratio": np.array([win.get(k, (0, np.nan))[1] for k in range(fr.nwedges)],
                                           np.float32),
                     "dof_capped": np.array([p.min_dof_ratio is not None and k in win and
                                             win[k][1] < 0.999 * p.min_dof_ratio
                                             for k in range(fr.nwedges)])}


# ================================================================ curvelet_separation
@dataclass
class SepParams:
    mode: str = "threshold"          # threshold | bayesian
    # threshold mode: hard (keep |C D| > lambda |C M|) | soft (shrink by lambda |C M|; biased)
    # | debiased (support of hard, then least-squares refit of the kept coefficients)
    threshold: str = "hard"
    refit_iters: int = unit(None, 10)  # CG iterations of the debiased refit
    # primary-side weight, scalar or one per scale; None = 1.5 (threshold), 0.2 (bayesian)
    lambda1: float | list[float] | None = unit(None, None)
    lambda2: float | list[float] | None = unit(None, None)  # multiple-side weight (bayesian); None = 0.2
    mu: float = unit(None, 0.0)      # multiple-fidelity weight (bayesian; 0 = data fit only)
    iters: int = unit(None, 20)      # cap (bayesian)
    tol: float = unit(None, 1e-4)    # relative objective change to stop (bayesian)
    reweight: int = unit(None, 0)    # recompute weights every n iterations (0 = fixed)
    eps: float = unit(None, 1e-3)    # weight floor, relative to max |C D|
    output: str = "multiples"        # multiples | primaries (bayesian)
    patch: list[int] = unit(("traces", "samples"), default_factory=lambda: [64, 256])
    overlap: float = unit(None, 0.5)
    nscales: int = unit(None, 5)
    nangles: int = unit(None, 8)
    complex: bool = True
    scales: list[int] | None = unit(None, None)
    angles: list[float] | None = unit("deg", None)
    adapt_coarse: bool = True


def _check_sep(p: SepParams) -> None:
    _check_frame(p)
    if p.mode not in ("threshold", "bayesian"):
        raise ValueError("mode must be threshold|bayesian")
    if p.threshold not in ("soft", "hard", "debiased"):
        raise ValueError("threshold must be soft|hard|debiased")
    if p.refit_iters < 1:
        raise ValueError("refit_iters must be >= 1")
    if p.output not in ("multiples", "primaries"):
        raise ValueError("output must be multiples|primaries")
    for nm in ("lambda1", "lambda2"):
        v = getattr(p, nm)
        if v is None:
            continue
        vals = v if isinstance(v, list) else [v]
        if isinstance(v, list) and len(v) != p.nscales:
            raise ValueError(f"{nm}: one value per scale ({p.nscales}) or a scalar")
        if min(vals) < 0:
            raise ValueError(f"{nm} must be >= 0")
    if p.mode == "threshold" and p.threshold in ("hard", "debiased"):
        lam = lambdas(p)[0]
        vals = lam if isinstance(lam, list) else [lam]
        if min(vals) <= 1.0:
            raise ValueError("hard threshold needs lambda1 > 1 (at lambda1 = 1 a pure-multiple "
                             "coefficient, |C D| = |C M|, is kept or removed by rounding)")
    if p.mu < 0 or p.iters < 1 or p.tol < 0 or p.reweight < 0 or p.eps <= 0:
        raise ValueError("mu >= 0, iters >= 1, tol >= 0, reweight >= 0 and eps > 0 required")


def lambdas(p: SepParams):
    """(lambda1, lambda2) with the mode-dependent defaults resolved."""
    d1 = 1.5 if p.mode == "threshold" else 0.2
    return (d1 if p.lambda1 is None else p.lambda1), (0.2 if p.lambda2 is None else p.lambda2)


def _per_wedge(v, fr: WedgeFrame) -> np.ndarray:
    scales = np.array([w["scale"] for w in fr.layout])
    return (np.asarray(v, float)[scales] if isinstance(v, list) else np.full(len(scales), float(v)))[:, None, None]


def shrink(c, t, kind: str = "soft"):
    """Soft / hard threshold, magnitude-based (keeps the phase of complex values)."""
    a = np.abs(c)
    if kind == "hard":
        return np.where(a > t, c, 0.0)
    return c * np.maximum(1.0 - t / np.where(a > 0, a, 1.0), 0.0)


def refit(fr, D, support, x0, iters: int):
    """Least-squares refit on a support: min_x ||C^T (S x) - D||^2 by conjugate gradients
    (real inner product on the coefficients), started from x0 (the hard-thresholded
    coefficients). Removes the shrinkage bias of soft thresholding."""
    Dp = fr.pad(D)
    A = lambda c: fr.synthesis(c * support, crop=False)
    At = lambda y: fr.analysis_padded(y) * support
    x = x0 * support
    r = At(Dp - A(x))
    pdir = r.copy()
    rr = float(np.real(np.vdot(r, r)))
    for _ in range(iters):
        if rr <= 1e-30:
            break
        Ap = At(A(pdir))
        alpha = rr / max(float(np.real(np.vdot(pdir, Ap))), 1e-300)
        x = x + alpha * pdir
        r = r - alpha * Ap
        rn = float(np.real(np.vdot(r, r)))
        pdir = r + (rn / rr) * pdir
        rr = rn
    return x


def objective(fr, x1, x2, Dp, Mp, w1, w2, l1, l2, mu) -> float:
    A = lambda c: fr.synthesis(c, crop=False)
    r = A(x1 + x2) - Dp
    val = float(np.sum(l1 * w1 * np.abs(x1)) + np.sum(l2 * w2 * np.abs(x2)) + np.sum(r * r))
    if mu:
        q = A(x2) - Mp
        val += mu * float(np.sum(q * q))
    return val


def bayesian(fr, D, M, sel, p: SepParams):
    """Monotone FISTA (Beck & Teboulle 2009) on z = (x1, x2), one patch. The smooth
    part f = ||C^T(x1 + x2) - D||^2 + mu ||C^T x2 - M||^2 has a Lipschitz gradient with
    L = 2 + mu + sqrt(mu^2 + 4) (||C^T|| = 1); the prox is the weighted soft threshold
    with thresholds lambda w / L. Each step keeps the better of the new prox point and
    the previous iterate, so the objective never increases; momentum restarts when the
    weights are recomputed. Returns (x1, x2, objective history, converged)."""
    Dp, Mp = fr.pad(D), fr.pad(M)
    A = lambda c: fr.synthesis(c, crop=False)
    At = fr.analysis_padded
    cD, cM = At(Dp), At(Mp)
    floor = p.eps * float(np.abs(cD).max()) if np.any(cD) else p.eps
    lam1, lam2 = lambdas(p)
    l1 = _per_wedge(lam1, fr) * sel[:, None, None]
    l2 = _per_wedge(lam2, fr)
    off = ~sel[:, None, None]
    l2_obj = np.where(off, 0.0, l2)
    L = 2.0 + p.mu + np.sqrt(p.mu ** 2 + 4.0)

    def weights(xm, xp):
        return np.maximum(np.abs(xm), floor), np.where(off, 1e30, np.maximum(np.abs(xp), floor))

    def F(x1, x2):
        return objective(fr, x1, x2, Dp, Mp, w1, w2, l1, l2_obj, p.mu)

    x1, x2 = cD - cM, np.where(off, 0.0, cM)
    w1, w2 = weights(cM, cD - cM)
    y1, y2, t = x1, x2, 1.0
    fx = F(x1, x2)
    hist = [fx]
    converged = False
    for it in range(1, p.iters + 1):
        r = At(A(y1 + y2) - Dp)
        g1 = 2.0 * r
        g2 = g1 + (2.0 * p.mu * At(A(y2) - Mp) if p.mu else 0.0)
        z1 = shrink(y1 - g1 / L, l1 * w1 / L)
        z2 = shrink(y2 - g2 / L, l2 * w2 / L)
        fz = F(z1, z2)
        tn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        if fz <= fx:
            px1, px2 = x1, x2
            x1, x2, fx = z1, z2, fz
            y1 = x1 + ((t - 1.0) / tn) * (x1 - px1)
            y2 = x2 + ((t - 1.0) / tn) * (x2 - px2)
        else:                                    # keep x; move y towards z only
            y1 = x1 + (t / tn) * (z1 - x1)
            y2 = x2 + (t / tn) * (z2 - x2)
        t = tn
        hist.append(fx)
        if fz <= hist[-2] and abs(hist[-2] - hist[-1]) <= p.tol * max(abs(hist[-2]), 1e-300):
            converged = True                     # an accepted step that no longer helps
            break
        if p.reweight and it % p.reweight == 0:
            w1, w2 = weights(At(A(x2)), At(A(x1)))
            fx = F(x1, x2)
            y1, y2, t = x1, x2, 1.0
    return x1, x2, hist, converged


@register("curvelet_separation", SepParams, check=_check_sep)
def curvelet_separation(D, M, ctx, p: SepParams):
    """Curvelet-domain separation of primaries and multiples: thresholding (Herrmann et al.
    2007) or Bayesian (Wang et al. 2008)."""
    info = {"iters": [], "converged": [], "hist": []}

    def one(Dp, Mp, fr):
        sel = selected(fr, p)
        if p.mode == "threshold":
            cD, cM = fr.analysis(Dp), fr.analysis(Mp)
            t = _per_wedge(lambdas(p)[0], fr) * np.abs(cM)
            if p.threshold == "debiased":
                support = ~sel[:, None, None] | (np.abs(cD) > t)
                x1 = refit(fr, Dp, support, np.where(support, cD, 0.0), p.refit_iters)
            else:
                x1 = np.where(sel[:, None, None], shrink(cD, t, p.threshold), cD)
            return Dp - fr.synthesis(x1), {}
        x1, x2, hist, conv = bayesian(fr, Dp, Mp, sel, p)
        info["iters"].append(len(hist) - 1)
        info["converged"].append(conv)
        info["hist"].append(hist)
        return (fr.synthesis(x2) if p.output == "multiples" else Dp - fr.synthesis(x1)), {}

    matched, _, fr = by_patches(np.asarray(D, np.float64), np.asarray(M, np.float64), p, one)
    diag = {**_layout_diag(fr), "adapted": selected(fr, p)}
    if p.mode == "bayesian":
        n = max(len(h) for h in info["hist"])
        H = np.array([h + [h[-1]] * (n - len(h)) for h in info["hist"]])
        diag.update({"objective": H.sum(axis=0).astype(np.float64),
                     "iterations_max": int(max(info["iters"])),
                     "converged_all": bool(all(info["converged"]))})
    return matched, diag
