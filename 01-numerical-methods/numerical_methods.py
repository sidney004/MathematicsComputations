"""Core numerical methods: root finding, numerical differentiation,
composite trapezoidal integration, and empirical error analysis.

Every routine validates its inputs and reports *how* it terminated rather than
silently returning a number, because a numerical answer without its error
behaviour is not a result.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List

import numpy as np

Func = Callable[[float], float]


@dataclass
class RootResult:
    """Outcome of an iterative root finder."""
    root: float
    iterations: int
    converged: bool
    reason: str
    history: List[float] = field(default_factory=list)

    def __repr__(self) -> str:  # compact, notebook-friendly
        return (f"RootResult(root={self.root:.16g}, iterations={self.iterations}, "
                f"converged={self.converged}, reason='{self.reason}')")


# ---------------------------------------------------------------------------
# Root finding
# ---------------------------------------------------------------------------
def bisection(f: Func, a: float, b: float, tol: float = 1e-12,
              max_iter: int = 200) -> RootResult:
    """Find a root of continuous ``f`` on ``[a, b]`` by interval halving.

    Requires ``f(a) * f(b) <= 0`` (Intermediate Value Theorem). After ``n``
    steps the bracket width is ``(b - a) / 2**n``, so the number of steps to
    reach tolerance ``tol`` is ``ceil(log2((b - a) / tol))``.
    """
    if not (np.isfinite(a) and np.isfinite(b)):
        raise ValueError("Interval endpoints must be finite.")
    if a >= b:
        raise ValueError(f"Require a < b, got a={a}, b={b}.")
    if tol <= 0:
        raise ValueError("tol must be positive.")
    fa, fb = f(a), f(b)
    if np.isnan(fa) or np.isnan(fb):
        raise ValueError("f is NaN at an endpoint.")
    if fa == 0:
        return RootResult(a, 0, True, "exact root at a", [a])
    if fb == 0:
        return RootResult(b, 0, True, "exact root at b", [b])
    if np.sign(fa) == np.sign(fb):
        raise ValueError("f(a) and f(b) must have opposite signs (no bracketed root).")

    history = []
    for k in range(1, max_iter + 1):
        m = a + (b - a) / 2.0          # avoids overflow of (a + b) / 2
        fm = f(m)
        history.append(m)
        if fm == 0 or (b - a) / 2.0 < tol:
            return RootResult(m, k, True, "tolerance reached" if fm != 0 else "exact root", history)
        if np.sign(fm) == np.sign(fa):
            a, fa = m, fm
        else:
            b, fb = m, fm
    return RootResult(a + (b - a) / 2.0, max_iter, False, "max_iter reached", history)


def newton_raphson(f: Func, df: Func, x0: float, tol: float = 1e-12,
                   max_iter: int = 50, max_abs: float = 1e12) -> RootResult:
    """Newton's method x_{k+1} = x_k - f(x_k) / f'(x_k).

    Quadratically convergent near a simple root, but *not* globally
    convergent: it can stall on a zero derivative, diverge, or cycle. These
    failure modes are detected and reported instead of raising.
    """
    if tol <= 0:
        raise ValueError("tol must be positive.")
    x = float(x0)
    history = [x]
    for k in range(1, max_iter + 1):
        fx, dfx = f(x), df(x)
        if not np.isfinite(fx) or not np.isfinite(dfx):
            return RootResult(x, k, False, "non-finite function or derivative value", history)
        if dfx == 0:
            return RootResult(x, k, False, "zero derivative", history)
        x_new = x - fx / dfx
        history.append(x_new)
        if abs(x_new) > max_abs:
            return RootResult(x_new, k, False, "diverged", history)
        if abs(x_new - x) <= tol * max(1.0, abs(x_new)):
            return RootResult(x_new, k, True, "step below tolerance", history)
        x = x_new
    # cheap cycle detection for the report
    tail = np.array(history[-6:])
    if len(tail) >= 4 and np.allclose(tail[-1], tail[-3]) and not np.isclose(tail[-1], tail[-2]):
        return RootResult(x, max_iter, False, "2-cycle detected", history)
    return RootResult(x, max_iter, False, "max_iter reached", history)


# ---------------------------------------------------------------------------
# Numerical differentiation
# ---------------------------------------------------------------------------
def forward_difference(f: Func, x: float, h: float) -> float:
    """(f(x+h) - f(x)) / h  -- truncation error O(h)."""
    _check_h(h)
    return (f(x + h) - f(x)) / h


def backward_difference(f: Func, x: float, h: float) -> float:
    """(f(x) - f(x-h)) / h  -- truncation error O(h)."""
    _check_h(h)
    return (f(x) - f(x - h)) / h


def central_difference(f: Func, x: float, h: float) -> float:
    """(f(x+h) - f(x-h)) / (2h)  -- truncation error O(h^2)."""
    _check_h(h)
    return (f(x + h) - f(x - h)) / (2.0 * h)


def second_derivative(f: Func, x: float, h: float) -> float:
    """(f(x+h) - 2f(x) + f(x-h)) / h^2  -- truncation error O(h^2)."""
    _check_h(h)
    return (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h)


def _check_h(h: float) -> None:
    if not h > 0:
        raise ValueError("Step size h must be positive.")


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------
def trapezoid(f: Func, a: float, b: float, n: int) -> float:
    """Composite trapezoidal rule with ``n`` equal sub-intervals.

    T_n = h [ f(x_0)/2 + f(x_1) + ... + f(x_{n-1}) + f(x_n)/2 ],  h = (b-a)/n.
    Error: -(b-a) h^2 f''(xi) / 12 for some xi in (a, b).
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer.")
    if a == b:
        return 0.0
    sign = 1.0
    if a > b:                        # orientation: int_a^b = -int_b^a
        a, b, sign = b, a, -1.0
    x = np.linspace(a, b, n + 1)
    y = np.array([f(xi) for xi in x], dtype=float)
    h = (b - a) / n
    return sign * h * (0.5 * y[0] + y[1:-1].sum() + 0.5 * y[-1])


def trapezoid_samples(y, x) -> float:
    """Trapezoidal rule on (possibly non-uniform) samples."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    if y.shape != x.shape or y.ndim != 1 or len(y) < 2:
        raise ValueError("x and y must be 1-D arrays of equal length >= 2.")
    return float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2.0))


# ---------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------
def observed_order(hs, errors) -> float:
    """Least-squares slope of log(error) vs log(h): the empirical order p in
    error ~ C h^p. Zero errors are dropped (they carry no slope information)."""
    hs, errors = np.asarray(hs, float), np.abs(np.asarray(errors, float))
    mask = errors > 0
    if mask.sum() < 2:
        raise ValueError("Need at least two non-zero errors.")
    slope, _ = np.polyfit(np.log(hs[mask]), np.log(errors[mask]), 1)
    return float(slope)


def convergence_order(iterates, root: float) -> np.ndarray:
    """Estimate q_k = log(e_{k+1}/e_k) / log(e_k/e_{k-1}) from successive
    errors e_k = |x_k - root|. q ~ 1 is linear, q ~ 2 quadratic convergence."""
    e = np.abs(np.asarray(iterates, float) - root)
    e = e[e > 0]
    if len(e) < 3:
        return np.array([])
    return np.log(e[2:] / e[1:-1]) / np.log(e[1:-1] / e[:-2])
