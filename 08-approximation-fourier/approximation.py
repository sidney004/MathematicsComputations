"""Interpolation, approximation and Fourier analysis.

* Polynomial interpolation in barycentric form (numerically stable Lagrange).
* Interpolation nodes: equispaced vs Chebyshev; the Lebesgue constant.
* Natural cubic spline interpolation (tridiagonal system for the moments).
* Discrete least-squares polynomial fitting (via QR, in the Chebyshev basis).
* The discrete Fourier transform: O(n^2) definition and recursive radix-2 FFT.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def equispaced_nodes(n: int, a: float = -1.0, b: float = 1.0) -> np.ndarray:
    """n + 1 equally spaced nodes on [a, b]."""
    if n < 1:
        raise ValueError("n must be >= 1.")
    return np.linspace(a, b, n + 1)


def chebyshev_nodes(n: int, a: float = -1.0, b: float = 1.0) -> np.ndarray:
    """n + 1 Chebyshev points of the second kind, x_j = cos(j pi / n), mapped to [a, b]."""
    if n < 1:
        raise ValueError("n must be >= 1.")
    x = np.cos(np.pi * np.arange(n + 1) / n)
    return 0.5 * (a + b) + 0.5 * (b - a) * x[::-1]


# ---------------------------------------------------------------------------
# Barycentric interpolation
# ---------------------------------------------------------------------------
def barycentric_weights(x: np.ndarray) -> np.ndarray:
    """w_j = 1 / prod_{k != j} (x_j - x_k), rescaled to avoid overflow. O(n^2)."""
    x = np.asarray(x, float)
    if len(np.unique(x)) != len(x):
        raise ValueError("Interpolation nodes must be distinct.")
    diff = x[:, None] - x[None, :]
    np.fill_diagonal(diff, 1.0)
    # product computed in log space for robustness at large n
    sign = np.prod(np.sign(diff), axis=1)
    logw = -np.sum(np.log(np.abs(diff)), axis=1)
    w = sign * np.exp(logw - logw.max())
    return w


def barycentric_interpolate(x: np.ndarray, y: np.ndarray, t, w: np.ndarray | None = None) -> np.ndarray:
    """Evaluate the unique degree-n interpolant through (x_j, y_j) at t using the
    second (true) barycentric formula

        p(t) = sum_j w_j y_j / (t - x_j)  /  sum_j w_j / (t - x_j),

    which is backward stable (Higham 2004) and costs O(n) per point.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape.")
    w = barycentric_weights(x) if w is None else w
    t = np.atleast_1d(np.asarray(t, float))
    d = t[:, None] - x[None, :]
    exact = d == 0
    d[exact] = 1.0                                   # avoid division by zero
    c = w / d
    p = (c @ y) / c.sum(axis=1)
    rows, cols = np.nonzero(exact)
    p[rows] = y[cols]                                # t coincides with a node
    return p


def lebesgue_constant(x: np.ndarray, n_eval: int = 5000) -> float:
    """Lambda_n = max_t sum_j |l_j(t)|; ||f - p|| <= (1 + Lambda_n) ||f - p*||."""
    x = np.asarray(x, float)
    w = barycentric_weights(x)
    t = np.linspace(x.min(), x.max(), n_eval)
    t = t[~np.isin(t, x)]
    c = w / (t[:, None] - x[None, :])
    return float(np.max(np.sum(np.abs(c), axis=1) / np.abs(c.sum(axis=1))))


# ---------------------------------------------------------------------------
# Natural cubic spline
# ---------------------------------------------------------------------------
class NaturalCubicSpline:
    """C^2 piecewise cubic through (x_i, y_i) with S''(x_0) = S''(x_n) = 0.

    The second derivatives M_i solve the tridiagonal system
        h_{i-1} M_{i-1} + 2(h_{i-1} + h_i) M_i + h_i M_{i+1}
            = 6 [(y_{i+1} - y_i)/h_i - (y_i - y_{i-1})/h_{i-1}].
    Error O(h^4) for smooth f away from the ends (O(h^2) near them, because
    the natural end condition is generally wrong).
    """

    def __init__(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.ndim != 1 or x.shape != y.shape or len(x) < 3:
            raise ValueError("Need 1-D x, y of equal length >= 3.")
        if np.any(np.diff(x) <= 0):
            raise ValueError("x must be strictly increasing.")
        h = np.diff(x)
        n = len(x)
        A = np.zeros((n - 2, n - 2))
        rhs = 6 * (np.diff(y[1:]) / h[1:] - np.diff(y[:-1]) / h[:-1])
        for i in range(n - 2):
            A[i, i] = 2 * (h[i] + h[i + 1])
            if i > 0:
                A[i, i - 1] = h[i]
            if i < n - 3:
                A[i, i + 1] = h[i + 1]
        M = np.zeros(n)
        M[1:-1] = np.linalg.solve(A, rhs)
        self.x, self.y, self.h, self.M = x, y, h, M

    def __call__(self, t):
        t = np.asarray(t, float)
        x, y, h, M = self.x, self.y, self.h, self.M
        i = np.clip(np.searchsorted(x, t) - 1, 0, len(x) - 2)
        dx1, dx0 = x[i + 1] - t, t - x[i]
        return (M[i] * dx1**3 + M[i + 1] * dx0**3) / (6 * h[i]) \
            + (y[i] / h[i] - M[i] * h[i] / 6) * dx1 + (y[i + 1] / h[i] - M[i + 1] * h[i] / 6) * dx0


# ---------------------------------------------------------------------------
# Least squares
# ---------------------------------------------------------------------------
def chebyshev_vandermonde(t, degree: int) -> np.ndarray:
    """Columns T_0(t), ..., T_degree(t) via the three-term recurrence
    T_{k+1} = 2 t T_k - T_{k-1}; t assumed in [-1, 1]."""
    t = np.asarray(t, float)
    V = np.empty((t.size, degree + 1))
    V[:, 0] = 1.0
    if degree >= 1:
        V[:, 1] = t
    for k in range(1, degree):
        V[:, k + 1] = 2 * t * V[:, k] - V[:, k - 1]
    return V


def least_squares_fit(t, y, degree: int):
    """Minimise ||y - V c|| in the Chebyshev basis (well conditioned, unlike
    monomials) by QR. Returns the coefficient vector c."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    if degree < 0 or degree >= t.size:
        raise ValueError("Need 0 <= degree < number of data points.")
    if np.any(np.abs(t) > 1 + 1e-12):
        raise ValueError("Data abscissae must lie in [-1, 1] (rescale first).")
    Q, R = np.linalg.qr(chebyshev_vandermonde(t, degree))
    return np.linalg.solve(R, Q.T @ y)


def chebyshev_eval(c, t) -> np.ndarray:
    return chebyshev_vandermonde(t, len(c) - 1) @ np.asarray(c, float)


# ---------------------------------------------------------------------------
# Fourier
# ---------------------------------------------------------------------------
def dft(x) -> np.ndarray:
    """X_k = sum_j x_j exp(-2 pi i j k / n)  by the definition: O(n^2)."""
    x = np.asarray(x, complex)
    n = x.size
    k = np.arange(n)
    return np.exp(-2j * np.pi * np.outer(k, k) / n) @ x


def fft(x) -> np.ndarray:
    """Recursive radix-2 Cooley-Tukey FFT: O(n log n). Length must be a power of 2.

    X_k = E_k + w^k O_k,  X_{k+n/2} = E_k - w^k O_k,  w = exp(-2 pi i / n),
    where E, O are the DFTs of the even- and odd-indexed samples.
    """
    x = np.asarray(x, complex)
    n = x.size
    if n == 0 or n & (n - 1):
        raise ValueError("Length must be a power of two.")
    if n <= 16:
        return dft(x)
    even, odd = fft(x[0::2]), fft(x[1::2])
    tw = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.concatenate([even + tw, even - tw])


def ifft(X) -> np.ndarray:
    """Inverse via conjugation: x = conj(FFT(conj(X))) / n."""
    X = np.asarray(X, complex)
    return np.conj(fft(np.conj(X))) / X.size
