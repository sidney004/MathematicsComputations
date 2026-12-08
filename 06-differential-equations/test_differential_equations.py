import numpy as np
import pytest
from scipy.integrate import solve_ivp

import differential_equations as de

decay = lambda t, y: -y                         # y' = -y, y = e^{-t}
osc = lambda t, y: np.array([y[1], -y[0]])      # x'' = -x


def global_error(method, n):
    r = method(decay, (0, 2), [1.0], n)
    return abs(r.y[-1, 0] - np.exp(-2))


def observed_order(method, ns=(20, 40, 80, 160)):
    e = [global_error(method, n) for n in ns]
    return np.polyfit(np.log(1 / np.array(ns)), np.log(e), 1)[0]


def test_euler_first_order():
    assert observed_order(de.euler) == pytest.approx(1.0, abs=0.05)


def test_rk4_fourth_order():
    assert observed_order(de.rk4) == pytest.approx(4.0, abs=0.1)


def test_backward_euler_first_order():
    jac = lambda t, y: np.array([[-1.0]])
    m = lambda f, ts, y0, n: de.backward_euler(f, jac, ts, y0, n)
    assert observed_order(m) == pytest.approx(1.0, abs=0.05)


def test_rk4_harmonic_oscillator_vs_exact():
    r = de.rk4(osc, (0, 10), [1.0, 0.0], 1000)
    assert np.allclose(r.y[:, 0], np.cos(r.t), atol=1e-9)


def test_rk45_meets_tolerance_and_matches_scipy():
    r = de.rk45(osc, (0, 10), [1.0, 0.0], rtol=1e-9, atol=1e-12)
    assert np.max(np.abs(r.y[:, 0] - np.cos(r.t))) < 1e-7
    ref = solve_ivp(osc, (0, 10), [1.0, 0.0], method="RK45", rtol=1e-11, atol=1e-13)
    assert abs(r.y[-1, 0] - ref.y[0, -1]) < 1e-7


def test_rk45_tighter_tolerance_needs_more_steps():
    loose = de.rk45(osc, (0, 10), [1.0, 0.0], rtol=1e-4, atol=1e-7)
    tight = de.rk45(osc, (0, 10), [1.0, 0.0], rtol=1e-10, atol=1e-13)
    assert tight.accepted > 3 * loose.accepted


def test_explicit_euler_unstable_on_stiff_problem():
    lam = 1000.0
    f = lambda t, y: -lam * (y - np.cos(t))
    r = de.euler(f, (0, 1), [0.0], 400)          # h = 2.5e-3 > 2/lam = 2e-3
    assert np.abs(r.y[-1, 0]) > 1e10


def test_backward_euler_stable_on_stiff_problem():
    lam = 1000.0
    f = lambda t, y: -lam * (y - np.cos(t))
    jac = lambda t, y: np.array([[-lam]])
    r = de.backward_euler(f, jac, (0, 1), [0.0], 50)  # h = 0.02, 10x the explicit limit
    ref = solve_ivp(f, (0, 1), [0.0], method="Radau", rtol=1e-10, atol=1e-12)
    assert abs(r.y[-1, 0] - ref.y[0, -1]) < 1e-3


def test_heat_ftcs_matches_exact_solution():
    L, alpha, nx = 1.0, 1.0, 51
    x = np.linspace(0, L, nx); dx = x[1] - x[0]
    dt = 0.4 * dx**2 / alpha; steps = int(round(0.1 / dt))
    u = de.heat_ftcs(np.sin(np.pi * x), alpha, dx, dt, steps)
    exact = np.sin(np.pi * x) * np.exp(-np.pi**2 * alpha * steps * dt)
    assert np.max(np.abs(u - exact)) < 5e-4


def test_heat_ftcs_unstable_above_half():
    x = np.linspace(0, 1, 51); dx = x[1] - x[0]
    u0 = np.sin(np.pi * x) + 1e-3 * np.sin(25 * np.pi * x)
    u = de.heat_ftcs(u0, 1.0, dx, 0.6 * dx**2, 400)
    assert np.max(np.abs(u)) > 1e3


def test_crank_nicolson_stable_with_large_steps():
    x = np.linspace(0, 1, 51); dx = x[1] - x[0]
    dt = 0.002                                    # r = 5, ten times the FTCS limit
    steps = 50
    u = de.heat_crank_nicolson(np.sin(np.pi * x), 1.0, dx, dt, steps)
    exact = np.sin(np.pi * x) * np.exp(-np.pi**2 * dt * steps)
    assert np.max(np.abs(u - exact)) < 5e-4      # measured 1.1e-4 (0.03% of the 0.37 amplitude)


def test_thomas_matches_dense_solve():
    rng = np.random.default_rng(0)
    n = 30
    a, c = rng.normal(size=n), rng.normal(size=n)
    b = 4 + np.abs(rng.normal(size=n))
    d = rng.normal(size=n)
    A = np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1)
    assert np.allclose(de.thomas(a, b, c, d), np.linalg.solve(A, d))


@pytest.mark.parametrize("span,n", [((1, 1), 10), ((1, 0), 10), ((0, 1), 0)])
def test_rejects_bad_arguments(span, n):
    with pytest.raises(ValueError):
        de.rk4(decay, span, [1.0], n)


def test_rejects_nonfinite_initial_condition():
    with pytest.raises(ValueError):
        de.euler(decay, (0, 1), [np.nan], 10)


def test_heat_rejects_bad_parameters():
    with pytest.raises(ValueError):
        de.heat_ftcs(np.zeros(5), -1.0, 0.1, 0.01, 1)
