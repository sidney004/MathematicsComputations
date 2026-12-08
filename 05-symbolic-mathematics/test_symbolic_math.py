"""SymPy-based tests. Expected answers were derived by hand; each one is also
checked numerically (without SymPy) in test_expected_values.py."""
import math

import pytest

sp = pytest.importorskip("sympy")
import symbolic_math as sm  # noqa: E402

x, y = sp.symbols("x y", real=True)
n, S, lam = sp.symbols("n S lambda", positive=True)


# --- simplification -----------------------------------------------------------
@pytest.mark.parametrize("expr,expected", [
    (sp.sin(x)**2 + sp.cos(x)**2, 1),
    ((x**2 - 1) / (x - 1), x + 1),
    (sp.sin(2 * x) / (2 * sp.sin(x)), sp.cos(x)),
    (sp.exp(sp.log(x**2 + 1)), x**2 + 1),
    ((x + 1)**3 - (x**3 + 3 * x**2 + 3 * x + 1), 0),
])
def test_simplification(expr, expected):
    assert sm.are_equivalent(sm.simplify_expression(expr), expected)


def test_factor():
    assert sp.factor(x**3 - 6 * x**2 + 11 * x - 6) == (x - 1) * (x - 2) * (x - 3)


def test_assumptions_matter():
    z = sp.Symbol("z")                       # no assumptions (complex)
    p = sp.Symbol("p", positive=True)
    assert sp.sqrt(x**2) == sp.Abs(x)        # real x
    assert sp.sqrt(p**2) == p                # positive p
    assert sp.sqrt(z**2) != z                # not simplified without assumptions


def test_exact_arithmetic():
    assert sp.sqrt(2)**2 - 2 == 0
    assert sp.Rational(1, 10) * 3 == sp.Rational(3, 10)


# --- differentiation ----------------------------------------------------------
@pytest.mark.parametrize("expr,expected", [
    (x**2 * sp.sin(x), 2 * x * sp.sin(x) + x**2 * sp.cos(x)),
    (sp.exp(x**2), 2 * x * sp.exp(x**2)),
    (sp.log(sp.cos(x)), -sp.tan(x)),
    (sp.atan(x), 1 / (1 + x**2)),
])
def test_first_derivatives(expr, expected):
    assert sm.are_equivalent(sm.derivative(expr, x), expected)


def test_higher_order_derivative():
    assert sm.are_equivalent(sm.derivative(sp.sin(x), x, 4), sp.sin(x))
    assert sm.derivative(x**5, x, 6) == 0


@pytest.mark.parametrize("order", [0, -1, 1.5])
def test_derivative_rejects_bad_order(order):
    with pytest.raises(ValueError):
        sm.derivative(x**2, x, order)


def test_gradient_hessian_rosenbrock():
    f = (1 - x)**2 + 100 * (y - x**2)**2
    g = sm.gradient(f, (x, y))
    assert sm.are_equivalent(g[0], -2 * (1 - x) - 400 * x * (y - x**2))
    assert sm.are_equivalent(g[1], 200 * (y - x**2))
    H = sm.hessian(f, (x, y)).subs({x: 1, y: 1})
    assert H == sp.Matrix([[802, -400], [-400, 200]])


# --- integration --------------------------------------------------------------
@pytest.mark.parametrize("expr", [x * sp.exp(x), sp.sin(x)**2, 1 / (x**2 + 1), x * sp.log(x), sp.sec(x)**2])
def test_antiderivatives_verify(expr):
    F = sm.antiderivative(expr, x)
    assert sm.verify_antiderivative(F, expr, x)


def test_known_antiderivative_forms():
    assert sm.are_equivalent(sm.antiderivative(x * sp.exp(x), x), (x - 1) * sp.exp(x))


@pytest.mark.parametrize("expr,a,b,expected", [
    (sp.sin(x), 0, sp.pi, 2),
    (sp.exp(-x**2), 0, sp.oo, sp.sqrt(sp.pi) / 2),
    (1 / x**2, 1, sp.oo, 1),
    (x**3 - 2 * x, -1, 2, sp.Rational(3, 4)),
])
def test_definite_integrals(expr, a, b, expected):
    assert sm.are_equivalent(sm.definite_integral(expr, x, a, b), expected)


def test_divergent_integral():
    assert sm.definite_integral(1 / x, x, 1, sp.oo) == sp.oo


def test_numeric_integral_check():
    exact, val, err, diff = sm.numeric_integral_check(sp.exp(-x**2), x, 0, sp.oo)
    assert diff < 1e-10 and math.isclose(exact, math.sqrt(math.pi) / 2)


def test_non_elementary_raises():
    with pytest.raises(sm.NoClosedFormError):
        sm.antiderivative(x**x, x)


# --- equation solving -----------------------------------------------------------
def test_polynomial_roots():
    sols = sm.solve_equation(x**3 - 6 * x**2 + 11 * x, 6, x)
    assert sols == sp.FiniteSet(1, 2, 3)
    assert sm.verify_solutions(x**3 - 6 * x**2 + 11 * x, 6, x, sols)


def test_domain_matters():
    assert sm.solve_equation(x**2, -1, x, domain=sp.S.Reals) == sp.EmptySet
    assert sm.solve_equation(x**2, -1, x, domain=sp.S.Complexes) == sp.FiniteSet(-sp.I, sp.I)


def test_quadratic_formula_symbolic():
    a, b, c = sp.symbols("a b c")
    t = sp.Symbol("t")
    sols = sp.solve(a * t**2 + b * t + c, t)
    for s in sols:
        assert sp.simplify(a * s**2 + b * s + c) == 0


def test_verify_rejects_infinite_set():
    sols = sm.solve_equation(sp.sin(x), 0, x, domain=sp.S.Reals)
    with pytest.raises(ValueError):
        sm.verify_solutions(sp.sin(x), 0, x, sols)


def test_transcendental_numeric():
    root = sp.nsolve(sp.cos(x) - x, x, 1)
    assert abs(float(root) - 0.7390851332151607) < 1e-12


def test_critical_points_rosenbrock():
    f = (1 - x)**2 + 100 * (y - x**2)**2
    pts = sm.critical_points(f, (x, y))
    assert pts == [{x: 1, y: 1}]
    assert sm.classify_critical_point(f, (x, y), pts[0]) == "local minimum"


def test_saddle_classification():
    assert sm.classify_critical_point(x**2 - y**2, (x, y), {x: 0, y: 0}) == "saddle point"
    assert sm.classify_critical_point(x**4 + y**4, (x, y), {x: 0, y: 0}).startswith("degenerate")


def test_exponential_mle_derivation():
    loglik = n * sp.log(lam) - lam * S
    assert sp.solve(sp.diff(loglik, lam), lam) == [n / S]
    assert sp.simplify(sp.diff(loglik, lam, 2)) == -n / lam**2   # concave => maximum


def test_newton_map_and_iteration():
    N, N_num = sm.newton_map(x**3 - 2 * x - 5, x)
    assert sm.are_equivalent(N, (2 * x**3 + 5) / (3 * x**2 - 2))
    t = 2.0
    for _ in range(8):
        t = N_num(t)
    assert abs(t - 2.0945514815423265) < 1e-14


def test_taylor_polynomial():
    T = sm.taylor_polynomial(sp.sin(x), x, 0, 7)
    assert sm.are_equivalent(T, x - x**3 / 6 + x**5 / 120 - x**7 / 5040)


def test_limits():
    k = sp.Symbol("k", positive=True, integer=True)
    assert sp.limit(sp.sin(x) / x, x, 0) == 1
    assert sp.limit((1 + 1 / k)**k, k, sp.oo) == sp.E
    assert sp.limit(1 / x, x, 0, "+") == sp.oo
    assert sp.limit(1 / x, x, 0, "-") == -sp.oo


def test_symbolic_linear_algebra():
    a, b, c, d = sp.symbols("a b c d")
    assert sp.expand(sp.Matrix([[a, b], [c, d]]).det() - (a * d - b * c)) == 0
    assert sp.Matrix([[2, 1], [1, 2]]).eigenvals() == {3: 1, 1: 1}
    sol = sp.linsolve([2 * x + y - 5, x - y - 1], [x, y])
    assert sol == sp.FiniteSet((2, 1))
