import numpy as np
import pytest
from numpy.polynomial import chebyshev as C
from scipy.interpolate import BarycentricInterpolator, CubicSpline

import approximation as ap

runge = lambda x: 1 / (1 + 25 * x**2)
t = np.linspace(-1, 1, 2001)


def test_interpolation_reproduces_polynomials_exactly():
    x = ap.chebyshev_nodes(6)
    p = lambda s: 3 * s**6 - s**3 + 2 * s - 7
    assert np.allclose(ap.barycentric_interpolate(x, p(x), t), p(t), atol=1e-12)


def test_interpolant_passes_through_nodes():
    x = ap.equispaced_nodes(9)
    y = np.sin(3 * x)
    assert np.allclose(ap.barycentric_interpolate(x, y, x), y)


def test_matches_scipy_barycentric():
    x = ap.chebyshev_nodes(20)
    y = np.exp(x) * np.cos(4 * x)
    ref = BarycentricInterpolator(x, y)(t)
    assert np.allclose(ap.barycentric_interpolate(x, y, t), ref, atol=1e-12)


def test_runge_phenomenon_equispaced_diverges_chebyshev_converges():
    err = lambda nodes: np.max(np.abs(ap.barycentric_interpolate(nodes, runge(nodes), t) - runge(t)))
    assert err(ap.equispaced_nodes(20)) > 10 * err(ap.equispaced_nodes(10))
    assert err(ap.chebyshev_nodes(80)) < 1e-6


def test_lebesgue_constants():
    lam_cheb = ap.lebesgue_constant(ap.chebyshev_nodes(30))
    lam_eq = ap.lebesgue_constant(ap.equispaced_nodes(30))
    assert lam_cheb < 2 / np.pi * np.log(30) + 1.1        # logarithmic growth bound
    assert lam_eq > 1e6                                   # exponential growth


def test_spline_matches_scipy_natural():
    x = np.sort(np.random.default_rng(0).uniform(0, 5, 15))
    y = np.sin(x)
    ref = CubicSpline(x, y, bc_type="natural")
    s = ap.NaturalCubicSpline(x, y)
    tt = np.linspace(x[0], x[-1], 500)
    assert np.allclose(s(tt), ref(tt), atol=1e-12)


def test_spline_fourth_order_in_interior():
    errs = []
    hs = []
    for n in [20, 40, 80, 160]:
        x = np.linspace(0, np.pi, n + 1)
        s = ap.NaturalCubicSpline(x, np.sin(x))     # sin'' = 0 at both ends: natural BC exact
        tt = np.linspace(0, np.pi, 3001)
        errs.append(np.max(np.abs(s(tt) - np.sin(tt)))); hs.append(np.pi / n)
    assert np.polyfit(np.log(hs), np.log(errs), 1)[0] == pytest.approx(4, abs=0.15)


def test_least_squares_matches_numpy_chebfit():
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(-1, 1, 200))
    y = np.cos(3 * x) + 0.05 * rng.standard_normal(200)
    assert np.allclose(ap.least_squares_fit(x, y, 8), C.chebfit(x, y, 8), atol=1e-10)


def test_chebyshev_vandermonde_matches_numpy():
    x = np.linspace(-1, 1, 33)
    assert np.allclose(ap.chebyshev_vandermonde(x, 10), C.chebvander(x, 10))


def test_fft_matches_numpy_and_dft():
    x = np.random.default_rng(2).standard_normal(1024) + 1j * np.random.default_rng(3).standard_normal(1024)
    assert np.allclose(ap.fft(x), np.fft.fft(x))
    assert np.allclose(ap.dft(x[:64]), np.fft.fft(x[:64]))


def test_ifft_roundtrip_and_parseval():
    x = np.random.default_rng(4).standard_normal(256)
    X = ap.fft(x)
    assert np.allclose(ap.ifft(X).real, x)
    assert np.sum(np.abs(x) ** 2) == pytest.approx(np.sum(np.abs(X) ** 2) / 256)


def test_fft_detects_frequencies():
    n = 512
    tt = np.arange(n) / n
    sig = 3 * np.sin(2 * np.pi * 50 * tt) + 1.5 * np.cos(2 * np.pi * 120 * tt)
    mag = np.abs(ap.fft(sig))[: n // 2] * 2 / n
    top = np.argsort(mag)[-2:]
    assert set(top) == {50, 120}
    assert mag[50] == pytest.approx(3) and mag[120] == pytest.approx(1.5)


@pytest.mark.parametrize("n", [0, 3, 100])
def test_fft_rejects_non_power_of_two(n):
    with pytest.raises(ValueError):
        ap.fft(np.ones(n))


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        ap.barycentric_weights(np.array([0.0, 1.0, 1.0]))
    with pytest.raises(ValueError):
        ap.NaturalCubicSpline([0, 2, 1], [1, 2, 3])
    with pytest.raises(ValueError):
        ap.least_squares_fit(np.linspace(-1, 1, 5), np.ones(5), 5)
    with pytest.raises(ValueError):
        ap.least_squares_fit(np.linspace(0, 2, 10), np.ones(10), 2)
