"""Numerical methods for differential equations.

ODEs:  explicit Euler, classical Runge-Kutta (RK4), adaptive Dormand-Prince
       RK45 with error control, and implicit (backward) Euler for stiff problems.
PDE:   the 1-D heat equation u_t = alpha u_xx with Dirichlet boundaries, solved
       by the explicit FTCS scheme and the implicit Crank-Nicolson scheme.

All solvers accept systems y' = f(t, y) with y a NumPy vector.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

RHS = Callable[[float, np.ndarray], np.ndarray]


@dataclass
class ODEResult:
    t: np.ndarray
    y: np.ndarray            # shape (len(t), dim)
    nfev: int                # number of right-hand-side evaluations
    accepted: int = 0
    rejected: int = 0


def _prepare(t_span, y0, h=None, n=None):
    t0, tf = map(float, t_span)
    if not tf > t0:
        raise ValueError("t_span must satisfy t_end > t_start.")
    y0 = np.atleast_1d(np.asarray(y0, dtype=float))
    if not np.all(np.isfinite(y0)):
        raise ValueError("Initial condition must be finite.")
    if n is None:
        if h is None or h <= 0:
            raise ValueError("Give a positive step h or a number of steps n.")
        n = int(np.ceil((tf - t0) / h - 1e-12))
    if n < 1:
        raise ValueError("Number of steps must be at least 1.")
    t = np.linspace(t0, tf, n + 1)
    return t, y0


# ---------------------------------------------------------------------------
# Fixed-step explicit methods
# ---------------------------------------------------------------------------
def euler(f: RHS, t_span, y0, n: int) -> ODEResult:
    """Explicit Euler  y_{k+1} = y_k + h f(t_k, y_k).  Global error O(h)."""
    t, y0 = _prepare(t_span, y0, n=n)
    h = t[1] - t[0]
    Y = np.empty((len(t), y0.size))
    Y[0] = y0
    for k in range(n):
        Y[k + 1] = Y[k] + h * np.asarray(f(t[k], Y[k]))
    return ODEResult(t, Y, nfev=n)


def rk4(f: RHS, t_span, y0, n: int) -> ODEResult:
    """Classical fourth-order Runge-Kutta.  Global error O(h^4)."""
    t, y0 = _prepare(t_span, y0, n=n)
    h = t[1] - t[0]
    Y = np.empty((len(t), y0.size))
    Y[0] = y0
    for k in range(n):
        tk, yk = t[k], Y[k]
        k1 = np.asarray(f(tk, yk))
        k2 = np.asarray(f(tk + h / 2, yk + h / 2 * k1))
        k3 = np.asarray(f(tk + h / 2, yk + h / 2 * k2))
        k4 = np.asarray(f(tk + h, yk + h * k3))
        Y[k + 1] = yk + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return ODEResult(t, Y, nfev=4 * n)


# ---------------------------------------------------------------------------
# Adaptive Dormand-Prince RK5(4)
# ---------------------------------------------------------------------------
_C = np.array([0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1])
_A = [
    [],
    [1 / 5],
    [3 / 40, 9 / 40],
    [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
]
_B5 = np.array([35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0])
_B4 = np.array([5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40])


def rk45(f: RHS, t_span, y0, rtol: float = 1e-6, atol: float = 1e-9,
         h0: float | None = None, max_steps: int = 100_000) -> ODEResult:
    """Adaptive Dormand-Prince 5(4) with local error control.

    Each step computes 5th- and embedded 4th-order solutions; their difference
    estimates the local error. A step is accepted when the scaled RMS error
    err = ||(y5 - y4) / (atol + rtol |y|)|| <= 1, and the next step size is
    h_new = h * min(5, max(0.2, 0.9 err^(-1/5))).
    """
    t0, tf = map(float, t_span)
    if not tf > t0:
        raise ValueError("t_span must satisfy t_end > t_start.")
    if rtol <= 0 or atol <= 0:
        raise ValueError("Tolerances must be positive.")
    y = np.atleast_1d(np.asarray(y0, dtype=float))
    h = h0 if h0 is not None else 0.01 * (tf - t0)
    t = t0
    ts, ys = [t], [y.copy()]
    nfev, acc, rej = 0, 0, 0
    k1 = np.asarray(f(t, y)); nfev += 1
    while t < tf:
        if acc + rej > max_steps:
            raise RuntimeError("Maximum number of steps exceeded (problem may be stiff).")
        h = min(h, tf - t)
        K = [k1]
        for i in range(1, 7):
            yi = y + h * sum(a * K[j] for j, a in enumerate(_A[i]))
            K.append(np.asarray(f(t + _C[i] * h, yi)))
        nfev += 6
        y5 = y + h * sum(b * k for b, k in zip(_B5, K))
        y4 = y + h * sum(b * k for b, k in zip(_B4, K))
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y5))
        err = np.sqrt(np.mean(((y5 - y4) / scale) ** 2))
        if err <= 1.0:
            t, y = t + h, y5
            k1 = K[6]                       # FSAL: last stage = f(t_new, y_new)
            ts.append(t); ys.append(y.copy()); acc += 1
        else:
            rej += 1
        factor = 5.0 if err == 0 else min(5.0, max(0.2, 0.9 * err ** (-0.2)))
        h *= factor
        if h < 1e-14 * max(1.0, abs(t)):
            raise RuntimeError("Step size underflow.")
    return ODEResult(np.array(ts), np.array(ys), nfev, acc, rej)


# ---------------------------------------------------------------------------
# Implicit Euler for stiff problems (Newton iteration on each step)
# ---------------------------------------------------------------------------
def backward_euler(f: RHS, jac: Callable[[float, np.ndarray], np.ndarray],
                   t_span, y0, n: int, newton_tol: float = 1e-12,
                   newton_max: int = 20) -> ODEResult:
    """Backward Euler  y_{k+1} = y_k + h f(t_{k+1}, y_{k+1}).  A-stable, O(h).

    The implicit equation G(z) = z - y_k - h f(t_{k+1}, z) = 0 is solved by
    Newton's method with Jacobian I - h J(t_{k+1}, z).
    """
    t, y0 = _prepare(t_span, y0, n=n)
    h = t[1] - t[0]
    d = y0.size
    Y = np.empty((len(t), d))
    Y[0] = y0
    nfev = 0
    for k in range(n):
        z = Y[k].copy()
        for _ in range(newton_max):
            G = z - Y[k] - h * np.asarray(f(t[k + 1], z)); nfev += 1
            J = np.eye(d) - h * np.atleast_2d(jac(t[k + 1], z))
            dz = np.linalg.solve(J, G)
            z -= dz
            if np.linalg.norm(dz) <= newton_tol * max(1.0, np.linalg.norm(z)):
                break
        else:
            raise RuntimeError(f"Newton iteration did not converge at step {k}.")
        Y[k + 1] = z
    return ODEResult(t, Y, nfev)


# ---------------------------------------------------------------------------
# Heat equation u_t = alpha u_xx on [0, L], u(0,t) = u(L,t) = 0
# ---------------------------------------------------------------------------
def heat_ftcs(u0: np.ndarray, alpha: float, dx: float, dt: float, steps: int) -> np.ndarray:
    """Explicit forward-time centred-space scheme.

    u_i^{n+1} = u_i^n + r (u_{i+1}^n - 2 u_i^n + u_{i-1}^n),  r = alpha dt / dx^2.
    Von Neumann analysis: stable iff r <= 1/2.
    """
    if alpha <= 0 or dx <= 0 or dt <= 0:
        raise ValueError("alpha, dx and dt must be positive.")
    u = np.asarray(u0, dtype=float).copy()
    r = alpha * dt / dx**2
    for _ in range(steps):
        u[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
        u[0] = u[-1] = 0.0
    return u


def heat_crank_nicolson(u0: np.ndarray, alpha: float, dx: float, dt: float, steps: int) -> np.ndarray:
    """Crank-Nicolson (trapezoidal in time): unconditionally stable, O(dt^2 + dx^2).

    (I - r/2 D) u^{n+1} = (I + r/2 D) u^n with D the second-difference matrix,
    solved with a tridiagonal (Thomas) algorithm at each step.
    """
    if alpha <= 0 or dx <= 0 or dt <= 0:
        raise ValueError("alpha, dx and dt must be positive.")
    u = np.asarray(u0, dtype=float).copy()
    m = len(u) - 2                       # interior points
    r = alpha * dt / dx**2
    a = np.full(m, -r / 2); b = np.full(m, 1 + r); c = np.full(m, -r / 2)
    for _ in range(steps):
        ui = u[1:-1]
        rhs = (1 - r) * ui
        rhs[1:] += r / 2 * ui[:-1]
        rhs[:-1] += r / 2 * ui[1:]
        u[1:-1] = thomas(a, b, c, rhs)
        u[0] = u[-1] = 0.0
    return u


def thomas(a, b, c, d) -> np.ndarray:
    """Solve a tridiagonal system (sub-diagonal a, diagonal b, super-diagonal c)
    in O(n). a[0] and c[-1] are ignored."""
    n = len(d)
    cp, dp = np.empty(n), np.empty(n)
    cp[0], dp[0] = c[0] / b[0], d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / denom if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom
    x = np.empty(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x
