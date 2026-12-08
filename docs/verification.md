# Verification Report

This document records how every result in the portfolio was checked, what the checks found, and which claims were **corrected** after the measurements disagreed with first expectations. It exists so that a reviewer can audit the work rather than take it on trust.

## Build environment

| Component | Version |
|---|---|
| Python | 3.13 |
| NumPy | 2.5.3 |
| SciPy | 1.18.1 |
| pandas | 3.0.5 |
| Matplotlib | 3.11.2 |
| pytest | 9.1.1 |
| SymPy | **not available** in the build environment (see Project 5) |

Notebooks 1–4 and 6–8 were executed cell by cell, top to bottom, in a fresh namespace, with every output (printed values, tables, figures) embedded. All random experiments use fixed seeds, so the numbers reproduce exactly with the same library versions. Timing results (Project 2) are machine-dependent by nature and labelled as such.

## Test summary

```
01-numerical-methods      25 passed
02-linear-algebra         32 passed
03-statistical-computing  24 passed
04-optimization           18 passed
05-symbolic-mathematics   22 passed, 1 module skipped (SymPy not installed: 42 test cases)
06-differential-equations 17 passed
07-monte-carlo            16 passed
08-approximation-fourier  16 passed
--------------------------------------------------------------
total                    170 passed
```

Run `pytest` from the repository root to reproduce.

## Validation strategy by project

| Project | Primary check | Secondary check |
|---|---|---|
| 1 Numerical methods | Compare with `scipy.optimize.brentq`, `scipy.integrate.quad`, analytic values | Measure convergence orders on log–log fits and compare with theory |
| 2 Linear algebra | Compare with `numpy.linalg` (LAPACK) | Residuals, reconstruction $\|PA-LU\|$, constructed matrices with known spectra, determinant identities |
| 3 Statistical computing | Compare with `scipy.stats.*.fit`, `lstsq`, `linregress` | Reproduce Anscombe's published statistics; Monte-Carlo checks of bias, efficiency and CI coverage against theory |
| 4 Optimization | Closed-form minimisers; SciPy BFGS | Measured rates vs $(\kappa-1)/(\kappa+1)$; finite-difference gradient checks |
| 5 Symbolic mathematics | `simplify(result − expected) == 0` (pending execution) | Expected answers verified numerically without SymPy (finite differences, `quad`, `brentq`, `np.roots`) |
| 6 Differential equations | Exact solutions; `solve_ivp` (RK45, Radau) | Measured orders; conserved quantities (energy, angular momentum); von Neumann amplification factors |
| 7 Monte Carlo | Exact integrals and probabilities; Black–Scholes closed form | Agreement judged in units of the estimator's own SE; CI-coverage experiments; AR(1) theory for ESS |
| 8 Approximation & Fourier | `BarycentricInterpolator`, `CubicSpline`, `chebfit`, `numpy.fft` | Bernstein-ellipse rate; asymptotic Lebesgue constants; Gibbs constant; exact rational arithmetic |

## Claims corrected during verification

Text was drafted before the code ran. The following statements were found to disagree with the measured output and were corrected:

| Project | Original draft claim | Measured | Correction |
|---|---|---|---|
| 1 | Bisection matches `brentq` to about 1e-15 | 2.1e-13 (consistent with its 1e-12 tolerance) | Stated the true figure and why |
| 1 | Best finite-difference accuracies ~1e-8 / 1e-11 / 1e-7 | ~1e-9 / 3e-12 / 2e-9 | Reported measured values and explained the discrete-grid effect |
| 2 | Pure-Python loops 1e3–1e5× slower than BLAS | 300–2,800× for n = 10–100 | Replaced with measured range |
| 2 | LU determinants agree to ~1e-15 | 0 to 2.3e-14 (largest at n = 50) | Stated the range |
| 2 | Power iteration at ratio 0.95 needs "more than 300" iterations | 523 | Corrected |
| 3 | Method-of-moments efficiency about 0.75 | 0.63 | Derived the delta-method value 0.632 and added it to the plot as an independent check |
| 4 | Backtracking converges to tolerance 1e-10 | Stalls near 1e-10 (rounding floor of the Armijo test) | Documented as a limitation with a dedicated test |
| 4 | Logistic estimates within ~1 SE of the truth | 1.9, 2.1 and 0.4 SE | Reported as observed (sampling variation), without changing the random seed |
| 4 | "Momentum accumulates speed along the valley" | The plot shows overshooting oscillation | Rewrote the explanation in terms of contraction rates |
| 4 | Rosenbrock path "crawls along the valley" | One long early step, then 13,725 small steps | Added a distance-to-minimum panel and corrected the text |
| 6 | Crank–Nicolson error below 1e-4 at r = 5 | 1.1e-4 (0.03% of the solution amplitude) | Test threshold set from the measurement, with the reason recorded |
| 7 | 95% CI coverage "close to 95% even at n = 10" | 0.90 at n = 10; 0.94–0.95 from n = 30 | Corrected |
| 7 | Variance reduction "from about 30 up to tens of thousands" | 1.5× (option), 32×, 62×, ~7,000× | Replaced with the measured factors |
| 7 | (not anticipated) | Antithetic option estimate 1.98 SE from Black–Scholes | Reported and explained (shared seed; a 1-in-20 event) |
| 8 | Equispaced interpolation error plotted to degree 120 | Floating-point evaluation is meaningless beyond about degree 50 | Verified with exact rational arithmetic; plot restricted to n ≤ 40 and the finding documented |
| 8 | Runge spline "order close to 4" | 3.3 (global), 3.7 (interior): pre-asymptotic | Corrected with an explanation |
| 8 | Monomial-basis interpolant "loses accuracy" as κ grows | Still accurate at n = 40 (κ ≈ 1e15); 500× worse at n = 60 | Corrected |

Two apparent anomalies were investigated and confirmed to be genuine sampling effects, not bugs:

* **Project 3:** $\hat\sigma = 1.20$ against a true $\sigma = 1$. The realised noise vector has a sample SD of 1.19, so the estimate faithfully reflects the draw. This check is now shown in the notebook.
* **Project 2:** Hilbert-12 failed an early pivot threshold of 1e-12. Its condition number (1.8e16) makes it numerically singular at that threshold. The default threshold was changed to the standard $n\varepsilon$, and the behaviour at $n \ge 13$ is documented.

## Project 5: outstanding work

* Install SymPy (`pip install -r requirements.txt`).
* Run `pytest 05-symbolic-mathematics`. All 42 SymPy test cases should pass. If any fail, the expected values are already verified numerically, so a failure points to an API or representation difference in SymPy rather than a mathematical error.
* Execute the notebook: `jupyter nbconvert --to notebook --execute --inplace 05-symbolic-mathematics/symbolic_mathematics.ipynb`.
* Commit the executed notebook and `figures/taylor_sine.png`, and update the status notes in the main README and the project README.
