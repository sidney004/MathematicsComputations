"""Linear algebra from first principles: matrix operations, LU factorisation
with partial pivoting, determinants, linear solves, and eigenvalue algorithms
(power iteration, inverse iteration, and the QR algorithm).

These implementations are written for clarity and are validated against
``numpy.linalg``; in production you would call LAPACK through NumPy/SciPy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class SingularMatrixError(ValueError):
    """Raised when a matrix is (numerically) singular."""


def _as_matrix(A, square: bool = False) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError(f"Expected a 2-D array, got shape {A.shape}.")
    if A.size == 0:
        raise ValueError("Matrix must be non-empty.")
    if square and A.shape[0] != A.shape[1]:
        raise ValueError(f"Expected a square matrix, got shape {A.shape}.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Matrix contains NaN or infinite entries.")
    return A


# ---------------------------------------------------------------------------
# Basic operations
# ---------------------------------------------------------------------------
def matmul(A, B) -> np.ndarray:
    """Matrix product by the definition (AB)_ij = sum_k A_ik B_kj.
    O(mnp) triple loop -- deliberately naive, for demonstration and testing."""
    A, B = _as_matrix(A), _as_matrix(B)
    m, n = A.shape
    n2, p = B.shape
    if n != n2:
        raise ValueError(f"Incompatible shapes {A.shape} and {B.shape}.")
    C = np.zeros((m, p))
    for i in range(m):
        for j in range(p):
            s = 0.0
            for k in range(n):
                s += A[i, k] * B[k, j]
            C[i, j] = s
    return C


def transpose(A) -> np.ndarray:
    A = _as_matrix(A)
    m, n = A.shape
    T = np.empty((n, m))
    for i in range(m):
        for j in range(n):
            T[j, i] = A[i, j]
    return T


# ---------------------------------------------------------------------------
# LU factorisation, determinant, solve
# ---------------------------------------------------------------------------
@dataclass
class LU:
    P: np.ndarray       # permutation matrix, P A = L U
    L: np.ndarray       # unit lower triangular
    U: np.ndarray       # upper triangular
    swaps: int          # number of row interchanges (sign of det P)


def lu_decompose(A, tol: float | None = None) -> LU:
    """Doolittle LU with partial pivoting: P A = L U.

    At step k the row with the largest |a_ik| (i >= k) is swapped into the
    pivot position, which bounds every multiplier |l_ik| <= 1 and keeps the
    elimination backward stable in practice. Raises SingularMatrixError when the
    best available pivot is below ``tol * max|A|`` (default tol = n * eps).
    """
    A = _as_matrix(A, square=True)
    n = A.shape[0]
    if tol is None:
        tol = n * np.finfo(float).eps
    U = A.copy()
    L = np.eye(n)
    perm = np.arange(n)
    swaps = 0
    scale = np.abs(A).max()
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(U[k:, k])))
        if abs(U[p, k]) <= tol * scale:
            raise SingularMatrixError(f"Matrix is singular to working precision (column {k}).")
        if p != k:
            U[[k, p], :] = U[[p, k], :]
            L[[k, p], :k] = L[[p, k], :k]
            perm[[k, p]] = perm[[p, k]]
            swaps += 1
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
            U[i, k] = 0.0
    if abs(U[-1, -1]) <= tol * scale:
        raise SingularMatrixError("Matrix is singular to working precision (last pivot).")
    P = np.eye(n)[perm]
    return LU(P, L, U, swaps)


def det(A) -> float:
    """Determinant via LU: det(A) = (-1)^swaps * prod(diag(U)). O(n^3).
    Returns 0.0 for matrices that are singular to working precision."""
    A = _as_matrix(A, square=True)
    try:
        f = lu_decompose(A)
    except SingularMatrixError:
        return 0.0
    return float((-1) ** f.swaps * np.prod(np.diag(f.U)))


def det_cofactor(A) -> float:
    """Determinant by Laplace (cofactor) expansion along the first row.
    O(n!) -- exponential cost; included only to contrast with LU."""
    A = _as_matrix(A, square=True)
    n = A.shape[0]
    if n == 1:
        return float(A[0, 0])
    if n == 2:
        return float(A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0])
    total = 0.0
    for j in range(n):
        minor = np.delete(np.delete(A, 0, axis=0), j, axis=1)
        total += (-1) ** j * A[0, j] * det_cofactor(minor)
    return total


def forward_substitution(L, b) -> np.ndarray:
    L, b = np.asarray(L, float), np.asarray(b, float)
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y


def back_substitution(U, y) -> np.ndarray:
    U, y = np.asarray(U, float), np.asarray(y, float)
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def solve(A, b) -> np.ndarray:
    """Solve A x = b via P A = L U:  L y = P b,  U x = y."""
    A = _as_matrix(A, square=True)
    b = np.asarray(b, dtype=float)
    if b.shape[0] != A.shape[0]:
        raise ValueError(f"b has length {b.shape[0]}, expected {A.shape[0]}.")
    f = lu_decompose(A)
    y = forward_substitution(f.L, f.P @ b)
    return back_substitution(f.U, y)


def inverse(A) -> np.ndarray:
    """Inverse by solving A X = I column by column (shown for completeness;
    prefer `solve` -- forming inverses is slower and less accurate)."""
    A = _as_matrix(A, square=True)
    n = A.shape[0]
    return np.column_stack([solve(A, e) for e in np.eye(n)])


def relative_residual(A, x, b) -> float:
    """||b - A x|| / (||A|| ||x|| + ||b||): a backward-error measure that is
    O(machine epsilon) for a backward-stable solver regardless of conditioning."""
    A, x, b = np.asarray(A, float), np.asarray(x, float), np.asarray(b, float)
    return float(np.linalg.norm(b - A @ x) /
                 (np.linalg.norm(A, 2) * np.linalg.norm(x) + np.linalg.norm(b)))


# ---------------------------------------------------------------------------
# Eigenvalues
# ---------------------------------------------------------------------------
@dataclass
class EigResult:
    value: float
    vector: np.ndarray
    iterations: int
    converged: bool
    history: list


def power_iteration(A, x0=None, tol: float = 1e-12, max_iter: int = 10_000,
                    seed: int = 0) -> EigResult:
    """Dominant eigenpair by power iteration  x_{k+1} = A x_k / ||A x_k||.

    Converges when |lambda_1| > |lambda_2|, with error decaying like
    |lambda_2 / lambda_1|^k. The eigenvalue estimate is the Rayleigh quotient
    x^T A x / x^T x. Fails (reports converged=False) when the dominant
    eigenvalue is not unique in modulus, e.g. +/-1 or a complex pair.
    """
    A = _as_matrix(A, square=True)
    n = A.shape[0]
    x = np.random.default_rng(seed).standard_normal(n) if x0 is None else np.asarray(x0, float)
    if np.linalg.norm(x) == 0:
        raise ValueError("Starting vector must be non-zero.")
    x = x / np.linalg.norm(x)
    lam = x @ A @ x
    history = [lam]
    for k in range(1, max_iter + 1):
        y = A @ x
        ny = np.linalg.norm(y)
        if ny == 0:
            return EigResult(0.0, x, k, True, history)   # x is in the null space
        x_new = y / ny
        lam_new = x_new @ A @ x_new
        history.append(lam_new)
        # residual-based stopping: ||A x - lambda x|| small
        if np.linalg.norm(A @ x_new - lam_new * x_new) <= tol * max(1.0, abs(lam_new)):
            return EigResult(float(lam_new), x_new, k, True, history)
        x, lam = x_new, lam_new
    return EigResult(float(lam), x, max_iter, False, history)


def inverse_iteration(A, shift: float, x0=None, tol: float = 1e-12,
                      max_iter: int = 500, seed: int = 0) -> EigResult:
    """Eigenpair closest to ``shift``: power iteration on (A - shift I)^{-1},
    implemented with one LU factorisation and repeated triangular solves."""
    A = _as_matrix(A, square=True)
    n = A.shape[0]
    f = lu_decompose(A - shift * np.eye(n))
    x = np.random.default_rng(seed).standard_normal(n) if x0 is None else np.asarray(x0, float)
    x = x / np.linalg.norm(x)
    history = []
    for k in range(1, max_iter + 1):
        y = back_substitution(f.U, forward_substitution(f.L, f.P @ x))
        x = y / np.linalg.norm(y)
        lam = x @ A @ x
        history.append(lam)
        if np.linalg.norm(A @ x - lam * x) <= tol * max(1.0, abs(lam)):
            return EigResult(float(lam), x, k, True, history)
    return EigResult(float(lam), x, max_iter, False, history)


def qr_gram_schmidt(A):
    """Thin QR by *modified* Gram-Schmidt (numerically better than classical)."""
    A = _as_matrix(A)
    m, n = A.shape
    Q = A.copy()
    R = np.zeros((n, n))
    for j in range(n):
        R[j, j] = np.linalg.norm(Q[:, j])
        if R[j, j] == 0:
            raise SingularMatrixError("Columns are linearly dependent.")
        Q[:, j] /= R[j, j]
        for k in range(j + 1, n):
            R[j, k] = Q[:, j] @ Q[:, k]
            Q[:, k] -= R[j, k] * Q[:, j]
    return Q, R


def qr_algorithm(A, tol: float = 1e-12, max_iter: int = 5000):
    """Unshifted QR algorithm for a real symmetric matrix:
    A_0 = A,  A_k = Q_k R_k,  A_{k+1} = R_k Q_k  (a similarity transform).
    A_k converges to a diagonal matrix of eigenvalues; Q_1 Q_2 ... accumulates
    the eigenvectors. Returns (eigenvalues sorted descending, eigenvectors, iterations).
    """
    A = _as_matrix(A, square=True)
    if not np.allclose(A, A.T):
        raise ValueError("qr_algorithm here is implemented for symmetric matrices only.")
    Ak = A.copy()
    V = np.eye(A.shape[0])
    for k in range(1, max_iter + 1):
        Q, R = qr_gram_schmidt(Ak)
        Ak = R @ Q
        V = V @ Q
        if np.linalg.norm(np.tril(Ak, -1)) <= tol * np.linalg.norm(Ak):
            break
    vals = np.diag(Ak)
    order = np.argsort(vals)[::-1]
    return vals[order], V[:, order], k
