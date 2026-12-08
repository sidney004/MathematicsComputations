# Skills: Evidence and Honest Assessment

This page separates what the repository **demonstrates** (with links to the evidence) from background knowledge it does **not** demonstrate, and from areas still in development.

> **Owner's note:** review and edit this page so it reflects your own assessment. Every "demonstrated" entry should be something you can explain and reproduce in an interview without notes.

## Demonstrated in this repository

| Skill | Evidence |
|---|---|
| Root finding and convergence analysis | [Project 1 §1–2](../01-numerical-methods/numerical_methods.ipynb): bisection and Newton, measured orders, four failure modes |
| Numerical differentiation and the truncation/round-off trade-off | [Project 1 §3](../01-numerical-methods/numerical_methods.ipynb): optimal-step experiment |
| Numerical integration and error analysis | [Project 1 §4](../01-numerical-methods/numerical_methods.ipynb): three convergence regimes, Euler–Maclaurin explanation |
| Numerical linear algebra (LU, pivoting, conditioning, backward stability) | [Project 2 §2–3](../02-linear-algebra/linear_algebra.ipynb) |
| Eigenvalue algorithms | [Project 2 §4](../02-linear-algebra/linear_algebra.ipynb): power, inverse and QR iteration with rate verification |
| Likelihood theory (MLE, Fisher information, Cramér–Rao bound) | [Project 3 §2, §4](../03-statistical-computing/statistical_computing.ipynb) |
| Method of moments and estimator comparison by simulation | [Project 3 §3–4](../03-statistical-computing/statistical_computing.ipynb) |
| Regression and statistical inference, including assumption checking | [Project 3 §5](../03-statistical-computing/statistical_computing.ipynb) |
| Convex optimisation theory and gradient methods | [Project 4 §2–3](../04-optimization/optimization.ipynb) |
| Applied parameter estimation | [Project 4 §5](../04-optimization/optimization.ipynb): logistic regression |
| Numerical ODEs: accuracy, adaptivity, stiffness | [Project 6 §1–4](../06-differential-equations/differential_equations.ipynb) |
| Numerical PDEs: finite differences, von Neumann stability | [Project 6 §5](../06-differential-equations/differential_equations.ipynb): heat equation |
| Monte Carlo integration, variance reduction, MCMC | [Project 7](../07-monte-carlo/monte_carlo.ipynb) |
| Stochastic processes (random walks, Brownian motion) | [Project 7 §4](../07-monte-carlo/monte_carlo.ipynb) |
| Approximation theory (interpolation, splines, least squares) | [Project 8 §1–4](../08-approximation-fourier/approximation.ipynb) |
| Fourier analysis and the FFT | [Project 8 §5](../08-approximation-fourier/approximation.ipynb) |
| Experimental validation and reproducibility | Every project: independent references, fixed seeds, [verification report](verification.md) |
| Python scientific stack | NumPy, SciPy, pandas, Matplotlib, Jupyter throughout |
| Software testing | 170 pytest tests, including edge cases and statistical tests |

## Partially demonstrated

| Skill | Status |
|---|---|
| Symbolic computation (SymPy) | Code, tests and notebook written ([Project 5](../05-symbolic-mathematics/)); expected values verified numerically; **execution pending** |
| Real analysis | Used informally (convergence arguments, Taylor remainders, the Intermediate Value Theorem); no formal proofs are presented |

## Background not demonstrated in this repository

| Area | Level |
|---|---|
| MATLAB | Academic exposure |
| R | Academic exposure |
| Differential geometry | Coursework knowledge; not applied here |

## Areas in development

* Advanced eigen-solvers (Hessenberg reduction, shifted/implicit QR, Krylov subspace methods)
* Higher-order and adaptive quadrature (Simpson, Gauss–Legendre, adaptive error control)
* Multi-dimensional and nonlinear PDE solvers; symplectic integrators
* Quasi-Monte Carlo and advanced MCMC (Hamiltonian Monte Carlo)
* Second-order and quasi-Newton optimisation implemented from scratch (BFGS is used here only as a reference)
* Performance-oriented numerical code (vectorisation strategy, compiled extensions)
