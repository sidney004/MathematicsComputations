import numpy as np
import pytest
from scipy import integrate, stats

import monte_carlo as mc


def test_integral_within_ci_and_error_scaling():
    exact = 1 - np.cos(1.0)                       # int_0^1 sin x dx
    r = mc.mc_integrate(np.sin, 0, 1, 100_000, seed=1)
    assert abs(r.value - exact) < 4 * r.std_error
    small = mc.mc_integrate(np.sin, 0, 1, 1_000, seed=1)
    assert small.std_error / r.std_error == pytest.approx(10, rel=0.1)   # 1/sqrt(n)


def test_multidimensional_volume_of_ball():
    inside = lambda u: (np.sum(u**2, axis=1) <= 1).astype(float)
    r = mc.mc_integrate(inside, [-1] * 5, [1] * 5, 200_000, seed=2)
    exact = np.pi**2.5 / 3.3233509704478426          # pi^(5/2) / Gamma(7/2)
    assert abs(r.value - exact) < 4 * r.std_error


def test_ci_coverage():
    exact = 1 / 3
    hits = sum(abs(mc.mc_integrate(lambda x: x**2, 0, 1, 500, seed=s).value - exact) <=
               1.96 * mc.mc_integrate(lambda x: x**2, 0, 1, 500, seed=s).std_error for s in range(1000))
    assert abs(hits / 1000 - 0.95) < 3 * np.sqrt(0.95 * 0.05 / 1000)


def test_antithetic_reduces_variance_for_monotone_f():
    plain = mc.mc_integrate(np.exp, 0, 1, 20_000, seed=3)
    anti = mc.mc_antithetic(np.exp, 20_000, seed=3)
    assert abs(anti.value - (np.e - 1)) < 4 * anti.std_error
    assert anti.std_error < plain.std_error / 4


def test_control_variate():
    r = mc.mc_control_variate(np.exp, lambda u: 1 + u, 1.5, 20_000, seed=4)
    plain = mc.mc_integrate(np.exp, 0, 1, 20_000, seed=4)
    assert abs(r.value - (np.e - 1)) < 4 * r.std_error
    assert r.std_error < plain.std_error / 5


def test_importance_sampling_rare_event():
    p_exact = stats.norm.sf(4)                    # P(Z > 4) ~ 3.2e-5
    ind = lambda x: (x > 4).astype(float)
    shifted = mc.mc_importance(ind, lambda rng, n: rng.normal(4, 1, n),
                               stats.norm(4, 1).pdf, stats.norm.pdf, 50_000, seed=5)
    assert abs(shifted.value - p_exact) < 4 * shifted.std_error
    assert shifted.std_error / p_exact < 0.02


def test_random_walk_moments():
    W = mc.random_walks(20_000, 100, seed=6)
    assert abs(W[:, -1].mean()) < 4 * 10 / np.sqrt(20_000)
    assert W[:, -1].var() == pytest.approx(100, rel=0.05)


def test_brownian_increment_variance():
    t, W = mc.brownian_paths(20_000, 50, T=2.0, seed=7)
    assert W[:, -1].var() == pytest.approx(2.0, rel=0.05)
    assert stats.kstest(W[:, -1] / np.sqrt(2.0), "norm").pvalue > 0.001


def test_option_price_matches_black_scholes():
    ref = mc.black_scholes_call(100, 105, 0.03, 0.2, 1.0)
    r = mc.gbm_european_call(100, 105, 0.03, 0.2, 1.0, 200_000, seed=8)
    assert abs(r.value - ref) < 4 * r.std_error


def test_metropolis_recovers_normal_target():
    res = mc.metropolis_hastings(lambda x: -0.5 * np.sum((x - 3) ** 2) / 4, [0.0], 60_000, 2.5,
                                 seed=9, burn_in=1_000)
    s = res.samples[:, 0]
    ess = mc.effective_sample_size(s)
    assert abs(s.mean() - 3) < 4 * 2 / np.sqrt(ess)
    assert s.std() == pytest.approx(2.0, rel=0.05)
    assert 0.2 < res.acceptance_rate < 0.7


def test_ess_of_ar1_matches_theory():
    rng = np.random.default_rng(10)
    phi, n = 0.9, 200_000
    e = rng.standard_normal(n)
    x = np.empty(n); x[0] = 0
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    assert mc.effective_sample_size(x) == pytest.approx(n * (1 - phi) / (1 + phi), rel=0.1)


def test_metropolis_rejects_bad_start_and_step():
    with pytest.raises(ValueError):
        mc.metropolis_hastings(lambda x: -np.inf, [0.0], 10, 1.0)
    with pytest.raises(ValueError):
        mc.metropolis_hastings(lambda x: 0.0, [0.0], 10, 0.0)


@pytest.mark.parametrize("n", [0, 1, 10.5])
def test_rejects_bad_n(n):
    with pytest.raises(ValueError):
        mc.mc_integrate(np.sin, 0, 1, n)


def test_rejects_bad_bounds():
    with pytest.raises(ValueError):
        mc.mc_integrate(np.sin, 1, 0, 100)
