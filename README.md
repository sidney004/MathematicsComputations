# Mathematics & Computational Science Portfolio

Eight projects that solve mathematical problems computationally. Each one states the theory, implements the algorithm in Python, runs experiments, and **validates every result against an independent reference**: an analytic solution, a library routine (SciPy/LAPACK), a published dataset, or a theoretical rate.

The guiding principle is simple: **a numerical answer without its error behaviour is not a result.** Every project therefore reports convergence orders, error bounds and failure modes alongside the answers, and corrects its own claims where the measurements disagreed with first expectations.

---

## Projects

| # | Project | What it demonstrates | Headline result |
|---|---|---|---|
| 1 | [Numerical Methods](01-numerical-methods/) | Bisection, Newton–Raphson, finite differences, trapezoidal rule, error analysis | Measured convergence orders match theory (Newton → 2, central differences 2, trapezoid 2 / 1.5 / exponential depending on the integrand) |
| 2 | [Linear Algebra](02-linear-algebra/) | LU with pivoting, determinants, linear systems, power/inverse iteration, QR algorithm | Forward error tracks κ(A)·ε on Hilbert matrices while the backward error stays near 1e-17 |
| 3 | [Statistical Computing](03-statistical-computing/) | MLE, method of moments, distributions/CLT, OLS regression with inference | Simulation study: gamma MLE reaches 97% of the Cramér–Rao bound; MoM plateaus at its predicted 63% |
| 4 | [Mathematical Optimization](04-optimization/) | Gradient descent (fixed, backtracking, momentum), convergence analysis, logistic regression | Measured rates match (κ−1)/(κ+1) to 4–5 digits; divergence appears exactly past α = 2/L |
| 5 | [Symbolic Mathematics](05-symbolic-mathematics/) | SymPy simplification, differentiation, integration, solving, with verification | ⚠️ Written; expected values verified numerically; **notebook not yet executed** (see status below) |
| 6 | [Differential Equations](06-differential-equations/) | Euler, RK4, adaptive RK45, stiffness and backward Euler, heat equation (FTCS, Crank–Nicolson) | Stability limits h < 2/\|λ\| and r ≤ ½ confirmed to the predicted digit; adaptive solver keeps Kepler invariants to 1e-8 |
| 7 | [Monte Carlo & Stochastic Simulation](07-monte-carlo/) | MC integration with CIs, variance reduction, Brownian motion, option pricing, Metropolis–Hastings | Monte Carlo beats the trapezoidal rule 50× in 8-D; importance sampling gives ~7,000× variance reduction on a rare event |
| 8 | [Interpolation, Approximation & Fourier](08-approximation-fourier/) | Barycentric interpolation, Chebyshev nodes, splines, least squares, FFT | Chebyshev convergence 0.0862 vs predicted 0.0863 decades/degree; Gibbs overshoot reproduced to 4 digits |

<p align="center">
  <img src="01-numerical-methods/figures/root_convergence.png" width="49%">
  <img src="02-linear-algebra/figures/hilbert_conditioning.png" width="49%">
</p>
<p align="center">
  <img src="03-statistical-computing/figures/mom_vs_mle_efficiency.png" width="49%">
  <img src="04-optimization/figures/gd_rate_vs_condition_number.png" width="49%">
</p>

## How each project is structured

Every notebook follows the same nine-part structure:

1. **Theory**: the mathematical background and the assumptions it rests on
2. **Equations**: the key formulas, error bounds and convergence rates
3. **Implementation**: readable Python in a separate module (notebooks import it)
4. **Sample inputs and outputs**: worked examples with printed results
5. **Visualisations**: convergence plots, error curves, geometry
6. **Edge cases**: degenerate, singular, divergent and out-of-domain inputs
7. **Independent validation**: comparison against a reference that does not share code with the implementation
8. **Numerical errors and limitations**: what can go wrong and why
9. **Conclusion**

## Verification

| Project | Unit tests | Notebook executed | Independent references |
|---|---|---|---|
| 1 Numerical methods | 25 passing | ✅ | `brentq`, `quad`, analytic values, theoretical orders |
| 2 Linear algebra | 32 passing | ✅ | `numpy.linalg` (LAPACK), constructed spectra, linear-solve cross-check |
| 3 Statistical computing | 24 passing | ✅ | `scipy.stats` fits, `lstsq`, `linregress`, Anscombe (1973), Cramér–Rao bound |
| 4 Optimization | 18 passing | ✅ | closed-form minimisers, SciPy BFGS, convergence theory |
| 5 Symbolic mathematics | 22 passing (numeric oracle checks); 42 SymPy cases pending | ⚠️ pending | finite differences, `quad`, `brentq`, substitution |
| 6 Differential equations | 17 passing | ✅ | exact solutions, `solve_ivp` (RK45, Radau), von Neumann analysis |
| 7 Monte Carlo | 16 passing | ✅ | exact integrals, Black–Scholes, AR(1) theory, CI coverage |
| 8 Approximation & Fourier | 16 passing | ✅ | SciPy interpolators, `numpy.fft`, exact rational arithmetic, Gibbs constant |

**Total: 170 tests passing.** Full details, including the claims that were corrected after the measurements came in, are in [`docs/verification.md`](docs/verification.md).

> **Project 5 status:** the build environment did not have SymPy, so its notebook is saved without outputs and its SymPy tests were skipped. Run the commands in [Quick start](#quick-start) to execute it, then update this table.

## Quick start

```bash
git clone https://github.com/sidney004/MathematicsComputations.git
cd MathematicsComputations
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest                                   # run all unit tests
bash scripts/run_all.sh                  # tests + re-execute every notebook in place
jupyter notebook                         # explore interactively
```

## Repository structure

```
MathematicsComputations/
├── README.md
├── requirements.txt
├── pytest.ini · conftest.py            # test configuration (each project importable)
├── common/plot_style.py                # shared, consistent figure style
├── docs/
│   ├── verification.md                 # how every result was validated
│   └── skills.md                       # demonstrated skills vs areas in development
├── scripts/run_all.sh                  # run tests and execute all notebooks
├── 01-numerical-methods/
│   ├── README.md
│   ├── numerical_methods.ipynb         # executed notebook
│   ├── numerical_methods.py            # implementation
│   ├── test_numerical_methods.py       # unit tests
│   └── figures/
├── 02-linear-algebra/                  # same layout
├── 03-statistical-computing/
├── 04-optimization/
├── 05-symbolic-mathematics/
├── 06-differential-equations/
├── 07-monte-carlo/
└── 08-approximation-fourier/
```

## Skills

A detailed, evidence-linked breakdown is in [`docs/skills.md`](docs/skills.md). In short:

**Demonstrated in this repository:** numerical analysis (convergence and error analysis, conditioning, floating-point effects), numerical linear algebra, numerical ODEs and PDEs (accuracy and stability), likelihood-based estimation and regression inference, Monte Carlo methods and MCMC, approximation theory and Fourier analysis, convex optimisation theory and gradient methods, simulation-based validation, and Python scientific computing (NumPy, SciPy, pandas, Matplotlib, pytest, Jupyter).

**Background not demonstrated here:** MATLAB and R (academic exposure), real analysis and differential geometry (coursework).

**Still developing:** symbolic computation with SymPy (Project 5 awaiting execution), advanced numerical linear algebra (shifted/implicit QR, Krylov methods), multi-dimensional PDE solvers, and production-grade numerical software practices.

## Tools

Python 3 · NumPy · SciPy · SymPy · pandas · Matplotlib · Jupyter · pytest

## Author

**Sidney Mwele Katua**: Mathematics & Computer Science · Data Science (ALX)
GitHub: [@sidney004](https://github.com/sidney004)

## License

[MIT](LICENSE)
