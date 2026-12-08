"""Monte Carlo methods and stochastic simulation.

* Plain Monte Carlo integration with a CLT-based confidence interval.
* Variance reduction: antithetic variates, control variates, importance sampling.
* Random walks and Brownian motion.
* Markov chain Monte Carlo: random-walk Metropolis-Hastings, with effective
  sample size from the autocorrelation function.

Every estimator returns its own standard error: a Monte Carlo estimate without
an uncertainty is not a result.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import stats


@dataclass
class MCEstimate:
    value: float
    std_error: float
    n: int

    def ci(self, level: float = 0.95):
        z = stats.norm.ppf(0.5 + level / 2)
        return self.value - z * self.std_error, self.value + z * self.std_error

    def __repr__(self) -> str:
        lo, hi = self.ci()
        return f"MCEstimate(value={self.value:.6f}, std_error={self.std_error:.2e}, n={self.n}, 95% CI=({lo:.6f}, {hi:.6f}))"


def _rng(seed):
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def _check_n(n):
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be an integer >= 2.")


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------
def mc_integrate(f: Callable, a, b, n: int, seed=None) -> MCEstimate:
    """Estimate int_A f(x) dx over the box A = [a, b] (scalar or vector bounds)
    by vol(A) * mean f(U_i), U_i ~ Uniform(A). Standard error vol * s / sqrt(n)."""
    _check_n(n)
    a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
    if a.shape != b.shape or np.any(b <= a):
        raise ValueError("Require a < b componentwise with matching shapes.")
    rng = _rng(seed)
    u = a + (b - a) * rng.random((n, a.size))
    vol = float(np.prod(b - a))
    fx = np.asarray(f(u if a.size > 1 else u[:, 0]), float)
    return MCEstimate(vol * fx.mean(), vol * fx.std(ddof=1) / np.sqrt(n), n)


def mc_antithetic(f: Callable, n: int, seed=None) -> MCEstimate:
    """int_0^1 f via antithetic pairs (f(U) + f(1-U))/2; n function evaluations.
    Reduces variance when f is monotone (negative correlation within pairs)."""
    _check_n(n)
    m = n // 2
    u = _rng(seed).random(m)
    pair = 0.5 * (np.asarray(f(u)) + np.asarray(f(1 - u)))
    return MCEstimate(pair.mean(), pair.std(ddof=1) / np.sqrt(m), 2 * m)


def mc_control_variate(f: Callable, g: Callable, g_mean: float, n: int, seed=None) -> MCEstimate:
    """int_0^1 f using control variate g with known mean:
    estimate mean(f - c (g - E g)) with the variance-optimal c = Cov(f,g)/Var(g),
    estimated from the same sample (introduces O(1/n) bias, negligible here)."""
    _check_n(n)
    u = _rng(seed).random(n)
    fx, gx = np.asarray(f(u), float), np.asarray(g(u), float)
    c = np.cov(fx, gx, ddof=1)[0, 1] / np.var(gx, ddof=1)
    y = fx - c * (gx - g_mean)
    return MCEstimate(y.mean(), y.std(ddof=1) / np.sqrt(n), n)


def mc_importance(f: Callable, sample_q: Callable, pdf_q: Callable, pdf_p: Callable,
                  n: int, seed=None) -> MCEstimate:
    """E_p[f(X)] = E_q[f(X) p(X)/q(X)] with X ~ q (importance sampling)."""
    _check_n(n)
    x = sample_q(_rng(seed), n)
    w = np.asarray(f(x), float) * pdf_p(x) / pdf_q(x)
    return MCEstimate(w.mean(), w.std(ddof=1) / np.sqrt(n), n)


# ---------------------------------------------------------------------------
# Random walks and Brownian motion
# ---------------------------------------------------------------------------
def random_walks(n_walks: int, n_steps: int, seed=None) -> np.ndarray:
    """Simple symmetric +/-1 random walks; returns positions, shape (n_walks, n_steps+1)."""
    if n_walks < 1 or n_steps < 1:
        raise ValueError("n_walks and n_steps must be positive.")
    steps = _rng(seed).choice([-1, 1], size=(n_walks, n_steps))
    return np.concatenate([np.zeros((n_walks, 1), dtype=int), np.cumsum(steps, axis=1)], axis=1)


def brownian_paths(n_paths: int, n_steps: int, T: float = 1.0, seed=None):
    """Standard Brownian motion on [0, T] from independent N(0, dt) increments.
    Returns (t, W) with W of shape (n_paths, n_steps+1)."""
    if n_paths < 1 or n_steps < 1 or T <= 0:
        raise ValueError("n_paths, n_steps and T must be positive.")
    dt = T / n_steps
    dW = _rng(seed).normal(0.0, np.sqrt(dt), size=(n_paths, n_steps))
    W = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(dW, axis=1)], axis=1)
    return np.linspace(0, T, n_steps + 1), W


def gbm_european_call(S0, K, r, sigma, T, n, seed=None, antithetic=False) -> MCEstimate:
    """Monte Carlo price of a European call under geometric Brownian motion,
    S_T = S0 exp((r - sigma^2/2) T + sigma sqrt(T) Z), payoff e^{-rT} max(S_T - K, 0)."""
    _check_n(n)
    rng = _rng(seed)
    if antithetic:
        z = rng.standard_normal(n // 2)
        z = np.concatenate([z, -z])
    else:
        z = rng.standard_normal(n)
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
    pay = np.exp(-r * T) * np.maximum(ST - K, 0.0)
    if antithetic:
        m = n // 2
        pair = 0.5 * (pay[:m] + pay[m:])
        return MCEstimate(pair.mean(), pair.std(ddof=1) / np.sqrt(m), 2 * m)
    return MCEstimate(pay.mean(), pay.std(ddof=1) / np.sqrt(n), n)


def black_scholes_call(S0, K, r, sigma, T) -> float:
    """Closed-form Black-Scholes price (the independent reference)."""
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(S0 * stats.norm.cdf(d1) - K * np.exp(-r * T) * stats.norm.cdf(d2))


# ---------------------------------------------------------------------------
# MCMC
# ---------------------------------------------------------------------------
@dataclass
class MCMCResult:
    samples: np.ndarray
    acceptance_rate: float


def metropolis_hastings(log_target: Callable, x0, n: int, step: float,
                        seed=None, burn_in: int = 0) -> MCMCResult:
    """Random-walk Metropolis: propose x' = x + step * N(0, I) and accept with
    probability min(1, pi(x') / pi(x)). Only an unnormalised log density is needed.
    The chain has pi as its stationary distribution (detailed balance)."""
    _check_n(n)
    if step <= 0:
        raise ValueError("step must be positive.")
    rng = _rng(seed)
    x = np.atleast_1d(np.asarray(x0, float))
    lp = log_target(x)
    if not np.isfinite(lp):
        raise ValueError("Starting point has zero target density.")
    out = np.empty((n, x.size))
    accepted = 0
    for i in range(n + burn_in):
        prop = x + step * rng.standard_normal(x.size)
        lp_prop = log_target(prop)
        if np.log(rng.random()) < lp_prop - lp:
            x, lp = prop, lp_prop
            if i >= burn_in:
                accepted += 1
        if i >= burn_in:
            out[i - burn_in] = x
    return MCMCResult(out, accepted / n)


def autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Sample autocorrelation rho(0..max_lag) of a 1-D series (FFT-based)."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    return acf[: max_lag + 1]


def effective_sample_size(x: np.ndarray) -> float:
    """ESS = n / (1 + 2 sum_k rho_k), summing until the first negative pair
    of autocorrelations (Geyer's initial positive sequence, simplified)."""
    x = np.asarray(x, float)
    n = len(x)
    rho = autocorrelation(x, min(n - 1, 10_000))
    s = 0.0
    for k in range(1, len(rho) - 1, 2):
        pair = rho[k] + rho[k + 1]
        if pair < 0:
            break
        s += pair
    return n / (1 + 2 * s)
