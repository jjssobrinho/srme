"""Eigen-analysis of the SRME series operator and the grazing taper of A."""

import numpy as np
import pytest

from srme import config as cfgmod
from srme.predict import eigen, srme
from srme.predict import operator as op

C = 1500.0


def test_eigenpairs_and_radius_on_a_known_matrix(rng):
    lam = np.array([1.3, -0.8, 0.6j, 0.2, 0.05])
    V = np.linalg.qr(rng.standard_normal((5, 5)))[0]
    Q = V @ np.diag(lam) @ np.linalg.inv(V)
    w, vec = eigen.eigenpairs(Q, threshold=0.5)
    assert np.allclose(np.abs(w), [1.3, 0.8, 0.6])
    assert eigen.spectral_radius(Q) == pytest.approx(1.3)
    assert np.allclose(np.linalg.norm(vec, axis=0), 1.0)
    for i in range(3):                                     # true eigenvectors
        assert np.allclose(Q @ vec[:, i], w[i] * vec[:, i], atol=1e-10)


def test_angle_and_position_distributions():
    n, dx, f = 512, 12.5, 20.0
    x = dx * np.arange(n)
    for th in (20.0, 50.0):
        kx = 2 * np.pi * f * np.sin(np.deg2rad(th)) / C
        kx = 2 * np.pi * np.round(kx * n * dx / (2 * np.pi)) / (n * dx)   # on the FFT grid
        d = eigen.angle_distribution(np.exp(1j * kx * x), dx, f, C)
        b = int(np.searchsorted(d["bins_deg"], np.degrees(np.arcsin(C * kx / (2 * np.pi * f))), "right")) - 1
        assert d["fraction"][b] > 0.99 and d["evanescent"] < 1e-12
    ev = eigen.angle_distribution(np.exp(1j * np.pi / dx * 0.9 * x), dx, 10.0, C)   # beyond k
    assert ev["evanescent"] > 0.99
    v = np.zeros(n)
    v[:40] = 1.0
    p = eigen.position_distribution(v, x, {"left": (0, 500), "rest": (500, 1e9)})
    assert p["left"] == pytest.approx(1.0) and p["rest"] == 0.0


def test_radius_of_a_flat_water_layer_matches_the_analytic_value():
    """Periodic line, laterally invariant water layer: AP is diagonal in kx with
    eigenvalues lambda/(1 - lambda), lambda = A P0 = -R exp(-2 i kz H) for propagating
    kx. Built with the operator itself, so rho(Q) must equal max |lambda/(1-lambda)|."""
    n, dx, f, H, R = 256, 12.5, 20.0, 450.0, 0.19
    inner = srme.Inner.from_shots(np.arange(n), dx)
    kx = op.kx_axis(n, dx, pad=1)
    assert len(kx) == n
    S = np.array([1.0 + 0.3j])
    A = op.kx_operator([f], kx, S, 7.5, dx, C)[0]
    k = 2 * np.pi * f / C
    prop = (kx ** 2 < k ** 2) & (np.abs(A) > 0)
    kz = np.sqrt(np.where(prop, k ** 2 - kx ** 2, 0.0))
    lam = np.where(prop, -R * np.exp(-2j * kz * H), 0.0)
    p0 = np.where(prop, lam / np.where(prop, A, 1.0), 0.0)
    p = p0 / (1.0 - A * p0)                                # free-surface multiples included
    Pc = np.fft.ifft(p[:, None] * np.fft.fft(np.eye(n), axis=0), axis=0)     # circulant P
    Q = eigen.series_matrix(Pc, A, inner)
    expect = float(np.max(np.abs(lam / (1 - lam))))
    assert eigen.spectral_radius(Q) == pytest.approx(expect, rel=1e-8)
    assert R / (1 + R) - 1e-9 <= expect <= R / (1 - R) + 1e-9


def test_grazing_taper_is_identity_below_theta1():
    freqs = np.array([10.0, 25.0, 40.0])
    kx = op.kx_axis(300, 12.5)
    S = np.ones(3, complex)
    A0 = op.kx_operator(freqs, kx, S, 7.5, 12.5, C)
    A1 = op.kx_operator(freqs, kx, S, 7.5, 12.5, C, grazing_taper=(60.0, 75.0))
    A2 = op.kx_operator(freqs, kx, S, 7.5, 12.5, C, grazing_taper=(60.0, 75.0), grazing_eps=0.1)
    k = 2 * np.pi * freqs[:, None] / C
    th = np.degrees(np.arcsin(np.clip(np.abs(kx)[None] / k, 0, 1)))
    prop = np.abs(kx)[None] < k
    below, beyond = prop & (th <= 60.0), prop & (th >= 75.0)
    assert np.array_equal(A1[below], A0[below]) and np.array_equal(A2[below], A0[below])
    assert np.all(A1[beyond] == 0) and np.all(A2[beyond] == 0)
    mid = prop & (th > 61) & (th < 74)
    assert np.all(np.abs(A1[mid]) < np.abs(A0[mid])) and np.all(np.abs(A2[mid]) <= np.abs(A1[mid]) + 1e-15)
    w = op.grazing_weight(freqs, kx, C, (60.0, 75.0))
    assert np.all((w >= 0) & (w <= 1)) and np.all(w[~prop] == 0)


def test_grazing_taper_validation():
    E = cfgmod.ConfigError
    for bad, msg in (({"grazing_taper": [75, 60]}, "theta1"), ({"grazing_taper": [60, 75], "angles": "vertical"}, "kx"),
                     ({"grazing_eps": 0.1}, "grazing_taper")):
        with pytest.raises(E, match=msg):
            cfgmod.from_dict({"operator": bad})
    cfgmod.from_dict({"operator": {"grazing_taper": [60, 75], "grazing_eps": 0.05}})
