# 05 · Symbolic Mathematics (SymPy)

Exact simplification, differentiation, integration and equation solving with SymPy. Every symbolic result is **independently verified**: antiderivatives are differentiated back, solutions are substituted back, and definite integrals and roots are compared with numerical methods.

> **Status: written and tested for correctness of expected values, but not yet executed.**
> SymPy was not available in the environment where this project was built, so `symbolic_mathematics.ipynb` is saved **without outputs** and `test_symbolic_math.py` (42 test cases) was skipped there.
> All hand-derived expected answers *were* verified numerically with NumPy/SciPy in `test_expected_values.py` (22 tests passing).
>
> **Before publishing, run locally:**
> ```bash
> pytest 05-symbolic-mathematics
> jupyter nbconvert --to notebook --execute --inplace 05-symbolic-mathematics/symbolic_mathematics.ipynb
> ```
> Fix anything that fails, commit the executed notebook and `figures/taylor_sine.png`, then delete this status note.

| Topic | Implementation | Independent check |
|---|---|---|
| Simplification, assumptions, exact arithmetic | `simplify_expression`, `are_equivalent` | numerical identity tests |
| Derivatives, gradient, Hessian | `derivative`, `gradient`, `hessian` | central finite differences |
| Indefinite / definite / improper integrals | `antiderivative`, `verify_antiderivative`, `definite_integral`, `numeric_integral_check` | differentiation; `scipy.integrate.quad` |
| Equation solving | `solve_equation` (solveset), `verify_solutions`, `nsolve` | substitution; `brentq` |
| Bridges to Projects 1, 3, 4 | `newton_map`, MLE derivation, `critical_points`, `classify_critical_point`, `taylor_polynomial` | numerical results from those projects |

## Files

| File | Purpose |
|---|---|
| `symbolic_mathematics.ipynb` | Theory, examples, verification, limitations, conclusion |
| `symbolic_math.py` | Helper functions with built-in verification |
| `test_symbolic_math.py` | 42 SymPy test cases (require SymPy) |
| `test_expected_values.py` | 22 NumPy/SciPy checks of the expected answers |

## Limitations

Results depend on symbol assumptions, and `simplify` is heuristic. Many integrals and equations have no closed form, so the helpers raise or fall back to numerical methods explicitly. Symbolic expressions can swell, so the workflow is to derive symbolically and evaluate numerically via `lambdify`.
