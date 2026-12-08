"""Independent numerical verification of the hand-derived answers used as
expected values in test_symbolic_math.py. Uses only NumPy/SciPy, so it runs
even where SymPy is not installed -- it validates the *test oracle* itself."""
import numpy as np
import pytest
from scipy import integrate, optimize

X = np.linspace(0.3, 2.7, 25)        # sample points avoiding singularities
H = 1e-5


def d(f, x):
    return (f(x + H) - f(x - H)) / (2 * H)


# --- simplification identities -------------------------------------------------
@pytest.mark.parametrize("lhs,rhs", [
    (lambda x: np.sin(x)**2 + np.cos(x)**2, lambda x: np.ones_like(x)),
    (lambda x: (x**2 - 1) / (x - 1), lambda x: x + 1),
    (lambda x: np.sin(2 * x) / (2 * np.sin(x)), np.cos),
    (lambda x: (x - 1) * (x - 2) * (x - 3), lambda x: x**3 - 6 * x**2 + 11 * x - 6),
])
def test_identities(lhs, rhs):
    xs = X[np.abs(X - 1) > 1e-3]
    assert np.allclose(lhs(xs), rhs(xs), rtol=1e-12, atol=1e-12)


# --- derivatives ------------------------------------------------------------------
@pytest.mark.parametrize("f,df", [
    (lambda x: x**2 * np.sin(x), lambda x: 2 * x * np.sin(x) + x**2 * np.cos(x)),
    (lambda x: np.exp(x**2), lambda x: 2 * x * np.exp(x**2)),
    (lambda x: np.log(np.cos(x)), lambda x: -np.tan(x)),
    (np.arctan, lambda x: 1 / (1 + x**2)),
])
def test_derivatives(f, df):
    xs = np.linspace(0.1, 1.4, 25)          # cos(x) > 0 here, so log(cos x) is defined
    assert np.allclose(d(f, xs), df(xs), rtol=1e-7)


def test_rosenbrock_gradient_and_hessian():
    f = lambda v: (1 - v[0])**2 + 100 * (v[1] - v[0]**2)**2
    g = lambda v: np.array([-2 * (1 - v[0]) - 400 * v[0] * (v[1] - v[0]**2), 200 * (v[1] - v[0]**2)])
    v = np.array([0.4, -0.3])
    fd = np.array([(f(v + e) - f(v - e)) / (2 * H) for e in np.eye(2) * H])
    assert np.allclose(fd, g(v), rtol=1e-7)
    Hfd = np.array([(g(np.array([1.0, 1.0]) + e) - g(np.array([1.0, 1.0]) - e)) / (2 * H) for e in np.eye(2) * H])
    assert np.allclose(Hfd, [[802, -400], [-400, 200]], rtol=1e-7)
    assert np.all(np.linalg.eigvalsh(np.array([[802, -400], [-400, 200.0]])) > 0)  # minimum


# --- integrals ------------------------------------------------------------------
def test_antiderivative_x_exp_x():
    F = lambda x: (x - 1) * np.exp(x)
    assert np.allclose(d(F, X), X * np.exp(X), rtol=1e-8)


@pytest.mark.parametrize("f,a,b,exact", [
    (np.sin, 0, np.pi, 2.0),
    (lambda x: np.exp(-x**2), 0, np.inf, np.sqrt(np.pi) / 2),
    (lambda x: 1 / x**2, 1, np.inf, 1.0),
    (lambda x: x**3 - 2 * x, -1, 2, 0.75),
])
def test_definite_integrals(f, a, b, exact):
    val, _ = integrate.quad(f, a, b)
    assert val == pytest.approx(exact, rel=1e-10)


def test_divergent_integral_grows_like_log():
    vals = [integrate.quad(lambda x: 1 / x, 1, B)[0] for B in (1e2, 1e4, 1e6)]
    assert np.allclose(vals, np.log([1e2, 1e4, 1e6]))       # unbounded => +infinity


# --- equation solving -----------------------------------------------------------
def test_cubic_roots():
    assert np.allclose(np.sort(np.roots([1, -6, 11, -6]).real), [1, 2, 3])


def test_cos_fixed_point():
    r = optimize.brentq(lambda t: np.cos(t) - t, 0, 1, xtol=1e-15)
    assert r == pytest.approx(0.7390851332151607, abs=1e-14)


def test_newton_map_and_wallis_root():
    N = lambda t: (2 * t**3 + 5) / (3 * t**2 - 2)
    t = 2.0
    for _ in range(8):
        t = N(t)
    assert t == pytest.approx(optimize.brentq(lambda s: s**3 - 2 * s - 5, 2, 3, xtol=1e-15), abs=1e-14)


def test_linear_system_and_eigenvalues():
    assert np.allclose(np.linalg.solve([[2, 1], [1, -1]], [5, 1]), [2, 1])
    assert np.allclose(np.sort(np.linalg.eigvalsh([[2, 1], [1, 2]])), [1, 3])


def test_taylor_sine_error_bound():
    T = lambda x: x - x**3 / 6 + x**5 / 120 - x**7 / 5040
    xs = np.linspace(-1, 1, 101)
    # T_7 = T_8 for sine, so the Lagrange remainder is |sin^(9)(xi)| |x|^9 / 9! <= 1/9! on [-1, 1]
    assert np.max(np.abs(np.sin(xs) - T(xs))) <= 1 / 362880


def test_limits_numerically():
    assert np.sin(1e-8) / 1e-8 == pytest.approx(1.0)
    assert (1 + 1 / 1e7) ** 1e7 == pytest.approx(np.e, rel=1e-6)


def test_exponential_mle_formula():
    rng = np.random.default_rng(0)
    data = rng.exponential(scale=1 / 3.0, size=500)
    nll = lambda lam: -(len(data) * np.log(lam) - lam * data.sum())
    res = optimize.minimize_scalar(nll, bounds=(1e-3, 50), method="bounded", options={"xatol": 1e-10})
    assert res.x == pytest.approx(len(data) / data.sum(), rel=1e-7)   # lambda_hat = n / S
