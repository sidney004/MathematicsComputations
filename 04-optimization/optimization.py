"""Gradient-based optimisation: fixed-step and backtracking gradient descent,
heavy-ball momentum, test objectives with known minimisers, a finite-difference
gradient checker, and logistic-regression parameter estimation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List

import numpy as np

Objective = Callable[[np.ndarray], float]
Gradient = Callable[[np.ndarray], np.ndarray]


@dataclass
class OptResult:
    x: np.ndarray
    fun: float
    iterations: int
    converged: bool
    reason: str
    path: List[np.ndarray] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    grad_norms: List[float] = field(default_factory=list)

    def __repr__(self) -> str:
        return (f"OptResult(x={np.array2string(self.x, precision=8)}, fun={self.fun:.6e}, "
                f"iterations={self.iterations}, converged={self.converged}, reason='{self.reason}')")


def gradient_descent(f: Objective, grad: Gradient, x0, lr: float = 1e-2,
                     tol: float = 1e-8, max_iter: int = 10_000,
                     line_search: str = "fixed", momentum: float = 0.0,
                     c1: float = 1e-4, shrink: float = 0.5,
                     diverge_at: float = 1e12) -> OptResult:
    """Minimise f by gradient descent.

    Update:   x_{k+1} = x_k - alpha_k grad f(x_k) + beta (x_k - x_{k-1})

    * line_search='fixed'        alpha_k = lr
    * line_search='backtracking' start at lr, halve until the Armijo condition
          f(x - a g) <= f(x) - c1 * a * ||g||^2   holds
    * momentum = beta in [0, 1) gives Polyak's heavy-ball method (fixed step only).

    Stops when ||grad f|| <= tol; reports divergence and non-finite values.
    """
    if lr <= 0:
        raise ValueError("Learning rate must be positive.")
    if not 0 <= momentum < 1:
        raise ValueError("momentum must lie in [0, 1).")
    if line_search not in ("fixed", "backtracking"):
        raise ValueError("line_search must be 'fixed' or 'backtracking'.")
    if momentum and line_search != "fixed":
        raise ValueError("momentum is implemented for fixed steps only.")
    x = np.array(x0, dtype=float)
    x_prev = x.copy()
    path, values, gnorms = [x.copy()], [f(x)], []
    for k in range(1, max_iter + 1):
        g = np.asarray(grad(x), dtype=float)
        gn = float(np.linalg.norm(g))
        gnorms.append(gn)
        if not np.isfinite(gn):
            return OptResult(x, values[-1], k, False, "non-finite gradient", path, values, gnorms)
        if gn <= tol:
            return OptResult(x, values[-1], k - 1, True, "gradient norm below tol", path, values, gnorms)
        if line_search == "fixed":
            step = lr
        else:
            step, fx = lr, values[-1]
            while f(x - step * g) > fx - c1 * step * gn**2:
                step *= shrink
                if step < 1e-16:
                    return OptResult(x, fx, k, False, "line search failed", path, values, gnorms)
        x_new = x - step * g + momentum * (x - x_prev)
        x_prev, x = x, x_new
        fx = f(x)
        path.append(x.copy())
        values.append(fx)
        if not np.isfinite(fx) or np.linalg.norm(x) > diverge_at:
            return OptResult(x, fx, k, False, "diverged", path, values, gnorms)
    return OptResult(x, values[-1], max_iter, False, "max_iter reached", path, values, gnorms)


# ---------------------------------------------------------------------------
# Objective functions with known minimisers
# ---------------------------------------------------------------------------
def quadratic(A, b):
    """f(x) = 1/2 x^T A x - b^T x for symmetric positive definite A.
    Unique minimiser x* = A^{-1} b; gradient A x - b; Hessian A."""
    A, b = np.asarray(A, float), np.asarray(b, float)
    if not np.allclose(A, A.T):
        raise ValueError("A must be symmetric.")
    if np.linalg.eigvalsh(A).min() <= 0:
        raise ValueError("A must be positive definite for a unique minimum.")
    f = lambda x: 0.5 * x @ A @ x - b @ x
    g = lambda x: A @ x - b
    return f, g


def rosenbrock(x, a: float = 1.0, b: float = 100.0) -> float:
    """f(x, y) = (a - x)^2 + b (y - x^2)^2, minimum 0 at (a, a^2)."""
    return float((a - x[0]) ** 2 + b * (x[1] - x[0] ** 2) ** 2)


def rosenbrock_grad(x, a: float = 1.0, b: float = 100.0) -> np.ndarray:
    return np.array([-2 * (a - x[0]) - 4 * b * x[0] * (x[1] - x[0] ** 2),
                     2 * b * (x[1] - x[0] ** 2)])


# ---------------------------------------------------------------------------
# Gradient check
# ---------------------------------------------------------------------------
def check_gradient(f: Objective, grad: Gradient, x, h: float = 1e-6) -> float:
    """Max relative discrepancy between an analytic gradient and a central
    finite-difference gradient (Project 1). Values ~1e-8 or smaller indicate
    a correct gradient; O(1) values indicate a bug."""
    x = np.asarray(x, float)
    fd = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h
        fd[i] = (f(x + e) - f(x - e)) / (2 * h)
    g = np.asarray(grad(x), float)
    return float(np.max(np.abs(g - fd) / np.maximum(1.0, np.abs(fd))))


# ---------------------------------------------------------------------------
# Logistic regression (parameter optimisation)
# ---------------------------------------------------------------------------
def sigmoid(z):
    """Numerically stable logistic function (no overflow for large |z|)."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logistic_loss(X, y, l2: float = 0.0):
    """Mean negative log-likelihood of logistic regression (+ optional ridge):

        L(w) = (1/n) sum [ log(1 + e^{x_i^T w}) - y_i x_i^T w ] + (l2/2) ||w||^2

    Convex; gradient (1/n) X^T (sigmoid(X w) - y) + l2 w.  Uses logaddexp for
    stability. Returns (f, grad, L) where L = ||X||_2^2 / (4n) + l2 is a
    Lipschitz constant of the gradient (so lr = 1/L is a safe fixed step).
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    if X.shape[0] != y.size:
        raise ValueError("X and y have different numbers of rows.")
    if not np.all(np.isin(y, [0.0, 1.0])):
        raise ValueError("Labels must be 0 or 1.")
    n = y.size

    def f(w):
        z = X @ w
        return float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * l2 * w @ w)

    def g(w):
        return X.T @ (sigmoid(X @ w) - y) / n + l2 * w

    L = np.linalg.norm(X, 2) ** 2 / (4 * n) + l2
    return f, g, L
