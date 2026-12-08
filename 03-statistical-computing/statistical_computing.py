"""Statistical computing: maximum likelihood, method of moments, and ordinary
least-squares regression with inference.

Closed-form estimators are used where they exist; otherwise the negative
log-likelihood is minimised numerically with SciPy. Every function validates
its data, because estimators silently fail on empty, constant or out-of-support
samples.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special, stats


def _check_sample(x, positive: bool = False, nonneg: bool = False, min_n: int = 1) -> np.ndarray:
    x = np.asarray(x, dtype=float).ravel()
    if x.size < min_n:
        raise ValueError(f"Need at least {min_n} observation(s), got {x.size}.")
    if not np.all(np.isfinite(x)):
        raise ValueError("Data contain NaN or infinite values.")
    if positive and np.any(x <= 0):
        raise ValueError("Data must be strictly positive for this model.")
    if nonneg and np.any(x < 0):
        raise ValueError("Data must be non-negative for this model.")
    return x


# ---------------------------------------------------------------------------
# Log-likelihoods
# ---------------------------------------------------------------------------
def loglik_normal(x, mu, sigma) -> float:
    x = np.asarray(x, float)
    n = x.size
    return float(-n / 2 * np.log(2 * np.pi) - n * np.log(sigma) - np.sum((x - mu) ** 2) / (2 * sigma**2))


def loglik_gamma(x, k, theta) -> float:
    """Gamma(shape k, scale theta): f(x) = x^{k-1} e^{-x/theta} / (Gamma(k) theta^k)."""
    x = np.asarray(x, float)
    n = x.size
    return float((k - 1) * np.sum(np.log(x)) - np.sum(x) / theta - n * special.gammaln(k) - n * k * np.log(theta))


# ---------------------------------------------------------------------------
# Maximum likelihood
# ---------------------------------------------------------------------------
def mle_normal(x):
    """Closed form: mu_hat = mean, sigma_hat^2 = (1/n) sum (x - mean)^2 (biased)."""
    x = _check_sample(x, min_n=2)
    mu = x.mean()
    sigma = np.sqrt(np.mean((x - mu) ** 2))
    if sigma == 0:
        raise ValueError("Sample variance is zero: sigma MLE is on the boundary (0).")
    return mu, sigma


def mle_exponential(x):
    """Rate lambda_hat = 1 / mean. Returns (lambda_hat, standard error) where
    SE = lambda_hat / sqrt(n) from the Fisher information I(lambda) = n / lambda^2."""
    x = _check_sample(x, nonneg=True)
    m = x.mean()
    if m == 0:
        raise ValueError("All observations are zero: rate MLE is infinite.")
    lam = 1.0 / m
    return lam, lam / np.sqrt(x.size)


def mle_poisson(x):
    """lambda_hat = mean; requires non-negative integers."""
    x = _check_sample(x, nonneg=True)
    if not np.allclose(x, np.round(x)):
        raise ValueError("Poisson data must be integers.")
    return x.mean()


def mle_gamma(x, method: str = "newton"):
    """MLE for Gamma(k, theta). Profiling out theta = mean / k gives the score
    equation for the shape alone:

        log k - digamma(k) = log(mean(x)) - mean(log x) =: s  (> 0 by Jensen)

    solved by Newton's method on k (method='newton'), or by direct numerical
    minimisation of the negative log-likelihood (method='optimize').
    """
    x = _check_sample(x, positive=True, min_n=2)
    s = np.log(x.mean()) - np.mean(np.log(x))
    if s <= 1e-14:
        raise ValueError("Sample is (numerically) constant: gamma MLE does not exist.")
    if method == "newton":
        k = (3 - s + np.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)   # Minka's initial approximation
        for _ in range(100):
            g = np.log(k) - special.digamma(k) - s
            dg = 1.0 / k - special.polygamma(1, k)
            step = g / dg
            k_new = k - step
            if k_new <= 0:
                k_new = k / 2
            if abs(k_new - k) < 1e-14 * k:
                k = k_new
                break
            k = k_new
        return k, x.mean() / k
    if method == "optimize":
        nll = lambda p: -loglik_gamma(x, np.exp(p[0]), np.exp(p[1]))   # log-parametrised => positivity
        k0, t0 = mom_gamma(x)
        res = optimize.minimize(nll, x0=np.log([k0, t0]), method="Nelder-Mead",
                                options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 5000})
        if not res.success:
            raise RuntimeError(f"Optimizer failed: {res.message}")
        return tuple(np.exp(res.x))
    raise ValueError("method must be 'newton' or 'optimize'.")


# ---------------------------------------------------------------------------
# Method of moments
# ---------------------------------------------------------------------------
def mom_normal(x):
    x = _check_sample(x, min_n=2)
    return x.mean(), np.sqrt(np.mean((x - x.mean()) ** 2))


def mom_gamma(x):
    """E[X] = k theta, Var[X] = k theta^2  =>  k = m^2 / v, theta = v / m."""
    x = _check_sample(x, positive=True, min_n=2)
    m, v = x.mean(), x.var()
    if v == 0:
        raise ValueError("Zero sample variance: moment estimators undefined.")
    return m**2 / v, v / m


def mom_uniform(x):
    """E[X] = (a+b)/2, Var[X] = (b-a)^2/12  =>  a,b = m -/+ sqrt(3 v).
    Note: the estimate can fail to contain all observations."""
    x = _check_sample(x, min_n=2)
    m, v = x.mean(), x.var()
    half = np.sqrt(3 * v)
    return m - half, m + half


def mle_uniform(x):
    """MLE for U(a, b) is (min, max): the likelihood (b-a)^{-n} is maximised by
    the tightest interval containing the data (a boundary, non-smooth MLE)."""
    x = _check_sample(x, min_n=1)
    return x.min(), x.max()


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------
@dataclass
class OLSResult:
    beta: np.ndarray
    se: np.ndarray
    t: np.ndarray
    p: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    sigma2: float
    r2: float
    adj_r2: float
    residuals: np.ndarray
    fitted: np.ndarray
    df: int


def ols(X, y, add_intercept: bool = True, alpha: float = 0.05) -> OLSResult:
    """Ordinary least squares  beta_hat = argmin ||y - X beta||^2.

    Solved through a QR factorisation X = QR (R beta = Q^T y), which avoids
    forming X^T X and squaring the condition number. Inference assumes
    i.i.d. N(0, sigma^2) errors:  Var(beta_hat) = sigma^2 (X^T X)^{-1}.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if X.ndim == 1:
        X = X[:, None]
    if X.shape[0] != y.size:
        raise ValueError("X and y have different numbers of rows.")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
        raise ValueError("Data contain NaN or infinite values.")
    if add_intercept:
        X = np.column_stack([np.ones(len(y)), X])
    n, p = X.shape
    if n <= p:
        raise ValueError(f"Need more observations ({n}) than parameters ({p}).")
    Q, R = np.linalg.qr(X)
    if np.min(np.abs(np.diag(R))) < 1e-10 * np.max(np.abs(np.diag(R))):
        raise ValueError("Design matrix is rank deficient (collinear predictors).")
    beta = np.linalg.solve(R, Q.T @ y)
    fitted = X @ beta
    resid = y - fitted
    df = n - p
    sigma2 = resid @ resid / df
    R_inv = np.linalg.inv(R)
    cov = sigma2 * (R_inv @ R_inv.T)            # (X^T X)^{-1} = R^{-1} R^{-T}
    se = np.sqrt(np.diag(cov))
    t = beta / se
    pval = 2 * stats.t.sf(np.abs(t), df)
    q = stats.t.ppf(1 - alpha / 2, df)
    tss = np.sum((y - y.mean()) ** 2)
    r2 = 1 - resid @ resid / tss if tss > 0 else np.nan
    adj = 1 - (1 - r2) * (n - 1) / df if tss > 0 else np.nan
    return OLSResult(beta, se, t, pval, beta - q * se, beta + q * se, sigma2, r2, adj, resid, fitted, df)
