"""``curvelet_separation``: sparsity-promoting primary/multiple separation in a
curvelet-like frame (:class:`srme.adapt.transforms.WedgeFrame`).

Primaries and multiples that overlap in time and offset usually differ in dip
and position, so they occupy different frame coefficients. With A the synthesis
operator (A A^T = I), b1 = D - M (primary estimate), b2 = M (multiple model):

``method: bayes`` (Saab, Wang, Yilmaz & Herrmann 2007; Herrmann, Wang &
Verschuur 2008) solves

    min  lambda1 ||x1||_{1,w1} + lambda2 ||x2||_{1,w2}
         + ||A x2 - b2||^2 + eta ||A (x1 + x2) - D||^2,
    w1 = max(|A^T b2|, eps),  w2 = max(|A^T b1|, eps)

by block-coordinate iterative soft thresholding (one proximal-gradient update
per block and iteration, step = 1 / Lipschitz constant):

    x1 <- S_{lambda1 w1 / (2 eta)} [ x1 - A^T (A (x1 + x2) - D) ]
    x2 <- S_{lambda2 w2 / (2 (1 + eta))} [ x2 - (A^T (A x2 - b2)
                                                 + eta A^T (A (x1 + x2) - D)) / (1 + eta) ]

starting from x1 = A^T b1, x2 = A^T b2. Coefficients where the model predicts
strong multiples are expensive for the primary estimate and vice versa.

``method: threshold`` (Herrmann, Boeniger & Verschuur 2007): one weighted soft
threshold of the data, x1 = S_{lambda1 |A^T M|}(A^T D).

Output: ``multiples`` (default) returns A x2 as the matched multiples (anything
the two signals do not explain stays in the primaries — conservative for
primaries); ``primaries`` returns D - A x1.
``eps`` is relative to the largest |coefficient| of the data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..transforms import WedgeFrame
from . import register


@dataclass
class Params:
    method: str = "bayes"            # bayes | threshold
    nscales: int = 4
    nangles: int = 8                 # orientations at the first directional scale
    lambda1: float = 1.0
    lambda2: float = 1.0
    eta: float = 1.0
    iters: int = 10
    eps: float = 1e-3
    output: str = "multiples"        # multiples | primaries


def _check(p: Params) -> None:
    if p.method not in ("bayes", "threshold"):
        raise ValueError("method must be bayes|threshold")
    if p.output not in ("multiples", "primaries"):
        raise ValueError("output must be multiples|primaries")
    if p.nscales < 2 or p.nangles < 2 or p.iters < 1:
        raise ValueError("nscales >= 2, nangles >= 2 and iters >= 1 required")
    if min(p.lambda1, p.lambda2, p.eta, p.eps) <= 0:
        raise ValueError("lambda1, lambda2, eta and eps must be > 0")


def soft(x, t):
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)


def _pad(fr: WedgeFrame, x):
    out = np.zeros((fr.nx, fr.nt2))
    out[:fr.shape[0], :fr.shape[1]] = x
    return out


@register("curvelet_separation", Params, check=_check)
def curvelet_separation(D, M, ctx, p: Params):
    fr = WedgeFrame(D.shape, p.nscales, p.nangles)
    D = np.asarray(D, np.float64)
    M = np.asarray(M, np.float64)
    cD, cM = fr.analysis(D), fr.analysis(M)
    floor = p.eps * float(np.max(np.abs(cD))) if np.any(cD) else p.eps
    if p.method == "threshold":
        x1 = soft(cD, p.lambda1 * np.abs(cM))
        x2 = cD - x1
    else:
        # work on the padded plane so A x and A^T y are exact adjoints
        Dp, b2 = _pad(fr, D), _pad(fr, M)
        x1, x2 = cD - cM, cM.copy()
        w1 = np.maximum(np.abs(cM), floor)
        w2 = np.maximum(np.abs(cD - cM), floor)
        t1 = p.lambda1 * w1 / (2 * p.eta)
        t2 = p.lambda2 * w2 / (2 * (1 + p.eta))
        A = lambda c: fr.synthesis(c, crop=False)
        At = fr.analysis_padded
        for _ in range(p.iters):
            r = At(A(x1 + x2) - Dp)
            x1 = soft(x1 - r, t1)
            r = At(A(x1 + x2) - Dp)
            x2 = soft(x2 - (At(A(x2) - b2) + p.eta * r) / (1 + p.eta), t2)
    prim = fr.synthesis(x1)
    mult = fr.synthesis(x2)
    matched = mult if p.output == "multiples" else D - prim
    scales = np.array([lab[0] for lab in fr.labels])
    e_model = np.sum(cM ** 2, axis=(1, 2))
    e_mult = np.sum(x2 ** 2, axis=(1, 2))
    e_prim = np.sum(x1 ** 2, axis=(1, 2))
    return matched, {"wedge_scale": scales,
                     "wedge_angle": np.array([lab[1] for lab in fr.labels]),
                     "energy_model": e_model.astype(np.float32),
                     "energy_multiples": e_mult.astype(np.float32),
                     "energy_primaries": e_prim.astype(np.float32),
                     "misfit": float(np.linalg.norm(prim + mult - D) / max(np.linalg.norm(D), 1e-30))}
