import math

import numpy as np
import pytest
from scipy import integrate, optimize

import numerical_methods as nm

f = lambda x: x**3 - 2 * x - 5          # Wallis' classic cubic
df = lambda x: 3 * x**2 - 2
ROOT = optimize.brentq(f, 2, 3, xtol=1e-15)   # independent reference


# --- bisection -------------------------------------------------------------
def test_bisection_matches_brentq():
    r = nm.bisection(f, 2, 3, tol=1e-13)
    assert r.converged
    assert abs(r.root - ROOT) < 1e-12


def test_bisection_iteration_count_matches_theory():
    tol = 1e-8
    r = nm.bisection(f, 2, 3, tol=tol)
    assert r.iterations == math.ceil(math.log2(1 / tol))


def test_bisection_exact_endpoint_root():
    r = nm.bisection(lambda x: x - 1, 1, 2)
    assert r.root == 1 and r.iterations == 0


@pytest.mark.parametrize("a,b", [(3, 4), (2, 2), (3, 2)])
def test_bisection_rejects_bad_brackets(a, b):
    with pytest.raises(ValueError):
        nm.bisection(f, a, b)


def test_bisection_rejects_nan_and_infinite():
    with pytest.raises(ValueError):
        nm.bisection(lambda x: float("nan"), 0, 1)
    with pytest.raises(ValueError):
        nm.bisection(f, -np.inf, 3)


def test_bisection_on_discontinuity_finds_sign_change_not_root():
    # 1/x changes sign on [-1, 1] but has no root: bisection converges to the pole.
    r = nm.bisection(lambda x: 1 / x if x != 0 else np.inf, -1, 1.5, tol=1e-10)
    assert abs(r.root) < 1e-9


# --- Newton -----------------------------------------------------------------
def test_newton_matches_brentq_and_is_fast():
    r = nm.newton_raphson(f, df, 2.0)
    assert r.converged and abs(r.root - ROOT) < 1e-14
    assert r.iterations <= 6


def test_newton_quadratic_convergence():
    r = nm.newton_raphson(f, df, 3.0, tol=1e-15)
    q = nm.convergence_order(r.history, ROOT)
    assert np.any(np.abs(q - 2) < 0.15)


def test_newton_zero_derivative():
    r = nm.newton_raphson(lambda x: x**2 - 1, lambda x: 2 * x, 0.0)
    assert not r.converged and r.reason == "zero derivative"


def test_newton_two_cycle():
    r = nm.newton_raphson(lambda x: x**3 - 2 * x + 2, lambda x: 3 * x**2 - 2, 0.0, max_iter=20)
    assert not r.converged and r.reason == "2-cycle detected"


def test_newton_divergence_cube_root():
    cbrt = lambda x: np.cbrt(x)
    dcbrt = lambda x: (1 / 3) * abs(x) ** (-2 / 3)
    r = nm.newton_raphson(cbrt, dcbrt, 0.1, max_iter=100)
    assert not r.converged  # iterates double in magnitude each step: x_{k+1} = -2 x_k


def test_newton_multiple_root_is_only_linear():
    r = nm.newton_raphson(lambda x: (x - 1) ** 2, lambda x: 2 * (x - 1), 2.0, tol=1e-10, max_iter=100)
    q = nm.convergence_order(r.history, 1.0)
    assert np.allclose(q[:10], 1.0, atol=1e-6)


# --- differentiation --------------------------------------------------------
def test_difference_orders():
    hs = np.logspace(-1, -3, 6)
    ef = [nm.forward_difference(np.sin, 1.0, h) - np.cos(1.0) for h in hs]
    ec = [nm.central_difference(np.sin, 1.0, h) - np.cos(1.0) for h in hs]
    e2 = [nm.second_derivative(np.sin, 1.0, h) + np.sin(1.0) for h in hs]
    assert abs(nm.observed_order(hs, ef) - 1) < 0.05
    assert abs(nm.observed_order(hs, ec) - 2) < 0.05
    assert abs(nm.observed_order(hs, e2) - 2) < 0.05


def test_backward_difference_exact_on_linear():
    assert nm.backward_difference(lambda x: 3 * x + 1, 2.0, 0.5) == pytest.approx(3.0)


@pytest.mark.parametrize("h", [0, -1e-3])
def test_difference_rejects_nonpositive_h(h):
    with pytest.raises(ValueError):
        nm.central_difference(np.sin, 1.0, h)


# --- trapezoid --------------------------------------------------------------
def test_trapezoid_vs_quad_and_order():
    exact, _ = integrate.quad(np.sin, 0, np.pi)
    ns = [8, 16, 32, 64, 128]
    errs = [nm.trapezoid(np.sin, 0, np.pi, n) - exact for n in ns]
    assert abs(errs[-1]) < 1.1e-4
    assert abs(nm.observed_order([np.pi / n for n in ns], errs) - 2) < 0.02


def test_trapezoid_exact_for_linear_and_reversed_limits():
    g = lambda x: 2 * x + 1
    assert nm.trapezoid(g, 0, 1, 1) == pytest.approx(2.0)
    assert nm.trapezoid(g, 1, 0, 3) == pytest.approx(-2.0)
    assert nm.trapezoid(g, 1, 1, 3) == 0.0


@pytest.mark.parametrize("n", [0, -2, 2.5])
def test_trapezoid_rejects_bad_n(n):
    with pytest.raises(ValueError):
        nm.trapezoid(np.sin, 0, 1, n)


def test_trapezoid_samples_matches_numpy():
    x = np.sort(np.random.default_rng(0).uniform(0, 2, 50))
    y = np.exp(x)
    assert nm.trapezoid_samples(y, x) == pytest.approx(np.trapezoid(y, x))


def test_observed_order_needs_data():
    with pytest.raises(ValueError):
        nm.observed_order([0.1, 0.01], [0.0, 0.0])
