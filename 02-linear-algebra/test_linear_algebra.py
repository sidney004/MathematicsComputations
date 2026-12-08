import numpy as np
import pytest
from scipy.linalg import hilbert

import linear_algebra as la

rng = np.random.default_rng(42)


def random_matrix(n):
    return rng.standard_normal((n, n))


def spd(n):
    M = rng.standard_normal((n, n))
    return M @ M.T + n * np.eye(n)


# --- basic ops ---------------------------------------------------------------
def test_matmul_and_transpose_match_numpy():
    A, B = rng.standard_normal((3, 5)), rng.standard_normal((5, 4))
    assert np.allclose(la.matmul(A, B), A @ B)
    assert np.allclose(la.transpose(A), A.T)


def test_matmul_shape_mismatch():
    with pytest.raises(ValueError):
        la.matmul(np.ones((2, 3)), np.ones((2, 3)))


@pytest.mark.parametrize("bad", [np.ones(3), np.ones((0, 0)), [[1, np.nan], [0, 1]]])
def test_rejects_malformed_input(bad):
    with pytest.raises(ValueError):
        la.det(bad)


# --- LU / det ----------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 5, 20])
def test_lu_reconstructs(n):
    A = random_matrix(n)
    f = la.lu_decompose(A)
    assert np.allclose(f.P @ A, f.L @ f.U)
    assert np.allclose(np.diag(f.L), 1) and np.all(np.abs(f.L) <= 1 + 1e-12)
    assert np.allclose(f.U, np.triu(f.U))


def test_lu_requires_pivoting():
    A = np.array([[0.0, 1.0], [1.0, 0.0]])  # naive elimination divides by zero
    f = la.lu_decompose(A)
    assert f.swaps == 1 and np.allclose(f.P @ A, f.L @ f.U)


@pytest.mark.parametrize("n", [2, 3, 6, 30])
def test_det_matches_numpy(n):
    A = random_matrix(n)
    assert la.det(A) == pytest.approx(np.linalg.det(A), rel=1e-10)


def test_cofactor_matches_lu():
    A = random_matrix(6)
    assert la.det_cofactor(A) == pytest.approx(la.det(A), rel=1e-10)


def test_det_properties():
    A, B = random_matrix(4), random_matrix(4)
    assert la.det(A @ B) == pytest.approx(la.det(A) * la.det(B), rel=1e-9)
    assert la.det(A.T) == pytest.approx(la.det(A), rel=1e-10)
    assert la.det(2 * A) == pytest.approx(2**4 * la.det(A), rel=1e-10)


def test_det_singular_is_zero():
    A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], float)
    assert la.det(A) == 0.0


# --- solve -------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 3, 10, 50])
def test_solve_matches_numpy(n):
    A, b = random_matrix(n), rng.standard_normal(n)
    x = la.solve(A, b)
    assert np.allclose(x, np.linalg.solve(A, b))
    assert la.relative_residual(A, x, b) < 1e-14


def test_solve_singular_raises():
    with pytest.raises(la.SingularMatrixError):
        la.solve([[1, 2], [2, 4]], [1, 2])


def test_solve_wrong_rhs_length():
    with pytest.raises(ValueError):
        la.solve(np.eye(3), np.ones(2))


def test_inverse():
    A = random_matrix(5)
    assert np.allclose(la.inverse(A) @ A, np.eye(5))


def test_hilbert_is_backward_stable_but_inaccurate():
    n = 10                     # cond(H_10) ~ 1.6e13
    H = hilbert(n)
    x_true = np.ones(n)
    b = H @ x_true
    x = la.solve(H, b)
    assert la.relative_residual(H, x, b) < 1e-15          # tiny backward error
    assert np.linalg.norm(x - x_true) / np.linalg.norm(x_true) > 1e-6  # large forward error


# --- eigenvalues -------------------------------------------------------------
def test_power_iteration_dominant_eigenpair():
    A = spd(6)
    r = la.power_iteration(A)
    w = np.linalg.eigvalsh(A)
    assert r.converged and r.value == pytest.approx(w[-1], rel=1e-10)
    assert np.linalg.norm(A @ r.vector - r.value * r.vector) < 1e-8


def test_power_iteration_fails_for_equal_modulus():
    r = la.power_iteration(np.array([[0.0, 1.0], [1.0, 0.0]]), max_iter=200)
    assert not r.converged


def test_power_iteration_rotation_complex_eigs():
    t = 0.3
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    assert not la.power_iteration(R, max_iter=500).converged


def test_inverse_iteration_finds_smallest():
    A = spd(6)
    w = np.linalg.eigvalsh(A)
    r = la.inverse_iteration(A, shift=0.0)
    assert r.converged and r.value == pytest.approx(w[0], rel=1e-10)


def test_qr_gram_schmidt():
    A = rng.standard_normal((6, 4))
    Q, R = la.qr_gram_schmidt(A)
    assert np.allclose(Q @ R, A) and np.allclose(Q.T @ Q, np.eye(4))


def test_qr_algorithm_symmetric():
    A = spd(5)
    vals, vecs, _ = la.qr_algorithm(A)
    assert np.allclose(vals, np.linalg.eigvalsh(A)[::-1], rtol=1e-9)
    assert np.allclose(A @ vecs, vecs * vals, atol=1e-7)


def test_qr_algorithm_rejects_nonsymmetric():
    with pytest.raises(ValueError):
        la.qr_algorithm(np.array([[1.0, 2.0], [0.0, 3.0]]))
