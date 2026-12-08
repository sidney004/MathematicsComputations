"""Symbolic mathematics with SymPy: simplification, differentiation,
integration and equation solving -- each paired with an independent check
(differentiate an antiderivative, substitute solutions back, compare a
definite integral with numerical quadrature).

The helpers deliberately *verify* rather than trust: a computer-algebra
system can return results that are only valid under assumptions, or no
closed form at all.
"""
from __future__ import annotations

import sympy as sp


class NoClosedFormError(ValueError):
    """Raised when SymPy cannot find an elementary/closed-form result."""


# ---------------------------------------------------------------------------
# Simplification
# ---------------------------------------------------------------------------
def simplify_expression(expr):
    """Return sympy.simplify(expr). Note: 'simplest' is heuristic; for a
    specific target form use expand/factor/cancel/trigsimp directly."""
    return sp.simplify(expr)


def are_equivalent(a, b) -> bool:
    """True if simplify(a - b) == 0. A True answer is reliable; a False
    answer can occasionally mean SymPy could not prove an identity."""
    return sp.simplify(a - b) == 0


# ---------------------------------------------------------------------------
# Differentiation
# ---------------------------------------------------------------------------
def derivative(expr, var, order: int = 1):
    if not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer.")
    return sp.diff(expr, var, order)


def gradient(expr, variables):
    return sp.Matrix([sp.diff(expr, v) for v in variables])


def hessian(expr, variables):
    return sp.hessian(expr, list(variables))


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------
def antiderivative(expr, var):
    """Indefinite integral (constant of integration omitted). Raises
    NoClosedFormError if SymPy returns an unevaluated Integral."""
    F = sp.integrate(expr, var)
    if F.has(sp.Integral):
        raise NoClosedFormError(f"No closed-form antiderivative found for {expr}.")
    return F


def verify_antiderivative(F, expr, var) -> bool:
    """Fundamental theorem of calculus check: d/dvar F == expr."""
    return sp.simplify(sp.diff(F, var) - expr) == 0


def definite_integral(expr, var, a, b):
    return sp.integrate(expr, (var, a, b))


def numeric_integral_check(expr, var, a, b):
    """Compare the exact definite integral with scipy.integrate.quad.
    Returns (exact_as_float, quad_value, quad_error_estimate, abs_difference)."""
    from scipy.integrate import quad
    exact = definite_integral(expr, var, a, b)
    if exact.has(sp.Integral):
        raise NoClosedFormError("Definite integral not evaluated symbolically.")
    f = sp.lambdify(var, expr, modules="numpy")
    val, err = quad(f, float(a), float(b))
    exact_f = float(exact)
    return exact_f, val, err, abs(exact_f - val)


# ---------------------------------------------------------------------------
# Equation solving
# ---------------------------------------------------------------------------
def solve_equation(lhs, rhs, var, domain=sp.S.Complexes):
    """Solve lhs = rhs for var over `domain` using solveset (returns a set,
    which makes 'no solution' (EmptySet) and infinite families explicit)."""
    return sp.solveset(sp.Eq(lhs, rhs), var, domain=domain)


def verify_solutions(lhs, rhs, var, solutions) -> bool:
    """Substitute each solution back into the equation. Only finite solution
    sets can be checked this way."""
    if not isinstance(solutions, sp.FiniteSet):
        raise ValueError("Can only verify a finite solution set.")
    return all(sp.simplify((lhs - rhs).subs(var, s)) == 0 for s in solutions)


def critical_points(expr, variables):
    """Solve grad f = 0. Returns a list of dicts {var: value}."""
    return sp.solve(list(gradient(expr, variables)), list(variables), dict=True)


def classify_critical_point(expr, variables, point) -> str:
    """Second-derivative test via the eigenvalues of the Hessian at `point`."""
    H = hessian(expr, variables).subs(point)
    eigs = [complex(sp.N(e)).real for e in H.eigenvals(multiple=True)]
    if all(e > 0 for e in eigs):
        return "local minimum"
    if all(e < 0 for e in eigs):
        return "local maximum"
    if any(e > 0 for e in eigs) and any(e < 0 for e in eigs):
        return "saddle point"
    return "degenerate (test inconclusive)"


# ---------------------------------------------------------------------------
# Bridges to the numerical projects
# ---------------------------------------------------------------------------
def taylor_polynomial(expr, var, x0, order: int):
    """Taylor polynomial of degree `order` about x0 (O-term removed)."""
    return sp.series(expr, var, x0, order + 1).removeO()


def newton_map(f, var):
    """Symbolic Newton iteration N(x) = x - f(x)/f'(x), simplified, plus a
    fast numerical version via lambdify."""
    N = sp.simplify(var - f / sp.diff(f, var))
    return N, sp.lambdify(var, N, modules="math")
