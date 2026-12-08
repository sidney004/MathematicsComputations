import numpy as np
import pytest
from scipy import stats

import statistical_computing as sc

rng = np.random.default_rng(7)


# --- MLE -----------------------------------------------------------------------
def test_mle_normal_matches_scipy():
    x = rng.normal(3, 2, 500)
    mu, sigma = sc.mle_normal(x)
    mu_s, sigma_s = stats.norm.fit(x)
    assert mu == pytest.approx(mu_s) and sigma == pytest.approx(sigma_s)


def test_mle_normal_maximises_loglik():
    x = rng.normal(0, 1, 200)
    mu, s = sc.mle_normal(x)
    best = sc.loglik_normal(x, mu, s)
    for dm, ds in [(0.01, 0), (-0.01, 0), (0, 0.01), (0, -0.01)]:
        assert sc.loglik_normal(x, mu + dm, s + ds) < best


def test_mle_exponential_matches_scipy():
    x = rng.exponential(scale=1 / 2.5, size=1000)
    lam, se = sc.mle_exponential(x)
    _, scale = stats.expon.fit(x, floc=0)
    assert lam == pytest.approx(1 / scale)
    assert se == pytest.approx(lam / np.sqrt(1000))


def test_mle_poisson():
    x = rng.poisson(4.2, 300)
    assert sc.mle_poisson(x) == pytest.approx(x.mean())
    with pytest.raises(ValueError):
        sc.mle_poisson([1.5, 2.0])


@pytest.mark.parametrize("method", ["newton", "optimize"])
def test_mle_gamma_matches_scipy(method):
    x = rng.gamma(shape=2.5, scale=1.7, size=2000)
    k, theta = sc.mle_gamma(x, method=method)
    k_s, _, theta_s = stats.gamma.fit(x, floc=0)
    assert k == pytest.approx(k_s, rel=1e-4) and theta == pytest.approx(theta_s, rel=1e-4)


def test_mle_gamma_newton_vs_optimize_agree_tightly():
    x = rng.gamma(shape=0.6, scale=3.0, size=800)    # shape < 1 is the harder case
    a = sc.mle_gamma(x, "newton")
    b = sc.mle_gamma(x, "optimize")
    assert np.allclose(a, b, rtol=1e-6)


@pytest.mark.parametrize("bad", [[], [1.0], [2.0, 2.0, 2.0], [1.0, -1.0, 3.0], [1.0, np.nan]])
def test_mle_gamma_rejects_bad_data(bad):
    with pytest.raises(ValueError):
        sc.mle_gamma(bad)


def test_mle_normal_constant_sample():
    with pytest.raises(ValueError):
        sc.mle_normal([5.0, 5.0, 5.0])


def test_mle_exponential_all_zero():
    with pytest.raises(ValueError):
        sc.mle_exponential([0.0, 0.0])


# --- Method of moments --------------------------------------------------------
def test_mom_gamma_consistent():
    x = rng.gamma(shape=3.0, scale=2.0, size=200_000)
    k, theta = sc.mom_gamma(x)
    assert k == pytest.approx(3.0, rel=0.02) and theta == pytest.approx(2.0, rel=0.02)


def test_mom_uniform_and_mle_uniform():
    x = rng.uniform(-1, 4, 100_000)
    a, b = sc.mom_uniform(x)
    assert a == pytest.approx(-1, abs=0.02) and b == pytest.approx(4, abs=0.02)
    lo, hi = sc.mle_uniform(x)
    assert lo >= -1 and hi <= 4 and lo == x.min()


def test_mom_uniform_can_exclude_data():
    # a skewed sample from U(0,1): MoM interval does not cover the maximum observation
    x = np.array([0.01, 0.02, 0.03, 0.05, 0.99])
    a, b = sc.mom_uniform(x)
    assert b < x.max()


def test_mom_normal_equals_mle_normal():
    x = rng.normal(size=50)
    assert np.allclose(sc.mom_normal(x), sc.mle_normal(x))


# --- Regression ----------------------------------------------------------------
def test_ols_matches_linregress():
    x = rng.uniform(0, 10, 80)
    y = 1.5 + 0.8 * x + rng.normal(0, 1, 80)
    r = sc.ols(x, y)
    lr = stats.linregress(x, y)
    assert r.beta[0] == pytest.approx(lr.intercept) and r.beta[1] == pytest.approx(lr.slope)
    assert r.se[1] == pytest.approx(lr.stderr) and r.se[0] == pytest.approx(lr.intercept_stderr)
    assert r.p[1] == pytest.approx(lr.pvalue, rel=1e-6, abs=1e-300)
    assert r.r2 == pytest.approx(lr.rvalue**2)


def test_ols_multiple_matches_lstsq():
    X = rng.normal(size=(200, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + 4 + rng.normal(0, 0.3, 200)
    r = sc.ols(X, y)
    Xd = np.column_stack([np.ones(200), X])
    assert np.allclose(r.beta, np.linalg.lstsq(Xd, y, rcond=None)[0])
    assert np.allclose(r.residuals @ Xd, 0, atol=1e-9)     # normal equations


def test_ols_exact_fit_has_zero_residual():
    x = np.arange(10.0)
    r = sc.ols(x, 2 * x + 1)
    assert np.allclose(r.beta, [1, 2]) and r.r2 == pytest.approx(1.0)


def test_ols_rank_deficient():
    x = rng.normal(size=50)
    with pytest.raises(ValueError):
        sc.ols(np.column_stack([x, 2 * x]), rng.normal(size=50))


def test_ols_too_few_rows_and_shape_mismatch():
    with pytest.raises(ValueError):
        sc.ols([1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        sc.ols(np.arange(5.0), np.arange(4.0))


def test_ols_ci_coverage():
    """Over many simulated datasets the 95% CI for the slope should cover the
    true value about 95% of the time (binomial tolerance)."""
    rng2 = np.random.default_rng(123)
    hits, reps = 0, 2000
    x = np.linspace(0, 1, 30)
    for _ in range(reps):
        y = 0.5 + 2.0 * x + rng2.normal(0, 0.5, 30)
        r = sc.ols(x, y)
        hits += r.ci_low[1] <= 2.0 <= r.ci_high[1]
    assert abs(hits / reps - 0.95) < 3 * np.sqrt(0.95 * 0.05 / reps)
