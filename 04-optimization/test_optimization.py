import numpy as np
import pytest
from scipy import optimize

import optimization as op

A = np.array([[3.0, 0.5], [0.5, 1.0]])
b = np.array([1.0, -2.0])
X_STAR = np.linalg.solve(A, b)


def test_quadratic_converges_to_solution():
    f, g = op.quadratic(A, b)
    L = np.linalg.eigvalsh(A).max()
    r = op.gradient_descent(f, g, [5.0, 5.0], lr=1 / L, tol=1e-12)
    assert r.converged and np.allclose(r.x, X_STAR, atol=1e-11)


def test_quadratic_linear_rate_matches_theory():
    eig = np.linalg.eigvalsh(A)
    mu, L = eig.min(), eig.max()
    f, g = op.quadratic(A, b)
    lr = 2 / (L + mu)
    r = op.gradient_descent(f, g, [5.0, 5.0], lr=lr, tol=1e-13)
    err = np.array([np.linalg.norm(p - X_STAR) for p in r.path])
    observed = np.exp(np.polyfit(np.arange(5, 25), np.log(err[5:25]), 1)[0])
    assert observed == pytest.approx((L - mu) / (L + mu), rel=1e-3)


def test_step_too_large_diverges():
    f, g = op.quadratic(A, b)
    L = np.linalg.eigvalsh(A).max()
    r = op.gradient_descent(f, g, [1.0, 1.0], lr=2.05 / L, max_iter=5000)
    assert not r.converged and r.reason == "diverged"


def test_backtracking_handles_bad_initial_step():
    f, g = op.quadratic(A, b)
    r = op.gradient_descent(f, g, [5.0, 5.0], lr=10.0, line_search="backtracking", tol=1e-8)
    assert r.converged and np.allclose(r.x, X_STAR, atol=1e-8)
    assert all(np.diff(r.values) <= 1e-15)          # monotone decrease (Armijo)


def test_backtracking_has_a_rounding_floor():
    # Near the minimum the Armijo decrease c1*a*||g||^2 falls below the rounding
    # error of f, so the gradient norm cannot be driven to 1e-12 this way.
    f, g = op.quadratic(A, b)
    r = op.gradient_descent(f, g, [5.0, 5.0], lr=1.0, line_search="backtracking", tol=1e-12, max_iter=3000)
    assert not r.converged and min(r.grad_norms) < 1e-8


def test_momentum_beats_plain_gd_on_ill_conditioned_quadratic():
    Ai = np.diag([100.0, 1.0])
    f, g = op.quadratic(Ai, np.zeros(2))
    plain = op.gradient_descent(f, g, [1.0, 1.0], lr=1 / 100, tol=1e-8)
    kappa = 100.0
    beta = ((np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)) ** 2
    lr = 4 / (np.sqrt(100) + 1) ** 2
    heavy = op.gradient_descent(f, g, [1.0, 1.0], lr=lr, momentum=beta, tol=1e-8)
    assert heavy.converged and heavy.iterations < plain.iterations / 3


def test_rosenbrock_backtracking_reaches_minimum():
    r = op.gradient_descent(op.rosenbrock, op.rosenbrock_grad, [-1.2, 1.0], lr=1.0,
                            line_search="backtracking", tol=1e-6, max_iter=50_000)
    assert r.converged and np.allclose(r.x, [1, 1], atol=1e-5)


def test_gradient_check():
    assert op.check_gradient(op.rosenbrock, op.rosenbrock_grad, [0.3, -0.7]) < 1e-7
    wrong = lambda x: op.rosenbrock_grad(x) * np.array([1.0, 0.5])
    assert op.check_gradient(op.rosenbrock, wrong, [0.3, -0.7]) > 1e-2


def test_logistic_matches_scipy_bfgs():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(400), rng.normal(size=(400, 2))])
    w_true = np.array([-0.5, 2.0, -1.0])
    y = (rng.uniform(size=400) < op.sigmoid(X @ w_true)).astype(float)
    f, g, L = op.logistic_loss(X, y)
    assert op.check_gradient(f, g, np.array([0.1, -0.2, 0.3])) < 1e-7
    r = op.gradient_descent(f, g, np.zeros(3), lr=1 / L, tol=1e-9, max_iter=100_000)
    ref = optimize.minimize(f, np.zeros(3), jac=g, method="BFGS", options={"gtol": 1e-10})
    assert r.converged and np.allclose(r.x, ref.x, atol=1e-6)


def test_logistic_separable_data_has_no_finite_minimiser():
    X = np.column_stack([np.ones(6), [-3, -2, -1, 1, 2, 3]])
    y = np.array([0, 0, 0, 1, 1, 1], float)
    f, g, L = op.logistic_loss(X, y)
    r = op.gradient_descent(f, g, np.zeros(2), lr=1 / L, tol=1e-10, max_iter=20_000)
    assert not r.converged and np.linalg.norm(r.x) > 5   # weights keep growing


def test_sigmoid_is_stable():
    s = op.sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert np.all(np.isfinite(s)) and np.allclose(s, [0, 0.5, 1])


@pytest.mark.parametrize("kwargs", [dict(lr=0), dict(lr=-1), dict(momentum=1.0),
                                    dict(line_search="exact"),
                                    dict(line_search="backtracking", momentum=0.5)])
def test_invalid_arguments(kwargs):
    f, g = op.quadratic(A, b)
    with pytest.raises(ValueError):
        op.gradient_descent(f, g, [0.0, 0.0], **kwargs)


def test_quadratic_rejects_indefinite():
    with pytest.raises(ValueError):
        op.quadratic(np.diag([1.0, -1.0]), np.zeros(2))
    with pytest.raises(ValueError):
        op.quadratic(np.array([[1.0, 2.0], [0.0, 1.0]]), np.zeros(2))


def test_logistic_rejects_bad_labels():
    with pytest.raises(ValueError):
        op.logistic_loss(np.ones((3, 1)), np.array([0, 1, 2]))
