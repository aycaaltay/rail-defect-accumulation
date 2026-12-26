"""ZIA: marginal likelihood against brute-force simulation, and the two fitting methods."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from railbayes.simulate import simulate_zia_inspections  # noqa: E402
from railbayes.zia import exact_posterior, fit_zia, log_likelihood, p_mle  # noqa: E402

L = 10.0


def _data(lam, p, m, seed):
    rng = np.random.default_rng(seed)
    t = rng.integers(2, 10, m).astype(float)
    _, Y, _ = simulate_zia_inspections(lam * L, p, t, rng)
    return Y, t


def test_likelihood_matches_simulated_frequencies():
    """Simulate a million four-inspection records and compare pattern frequencies with the formula."""
    rng = np.random.default_rng(0)
    lam, p, t = 0.3, 0.4, np.array([2.0, 5.0, 3.0, 4.0])
    n = 1_000_000
    N = rng.poisson(lam * t, size=(n, 4))
    Z = rng.random((n, 4)) < p
    Y = np.zeros_like(N)
    present = np.zeros(n, dtype=int)
    for i in range(4):
        present += N[:, i]
        Y[:, i] = np.where(Z[:, i], 0, present)
        present -= Y[:, i]
    for pattern in [(0, 0, 0, 0), (0, 0, 2, 0), (1, 0, 0, 3), (0, 0, 0, 5), (0, 4, 0, 0)]:
        freq = np.mean(np.all(Y == np.array(pattern), axis=1))
        prob = np.exp(log_likelihood(lam, p, np.array(pattern), t, 1.0))
        assert abs(freq - prob) < 4 * np.sqrt(prob / n) + 1e-5


def test_likelihood_sums_to_one_over_small_outcomes():
    lam, p, t = 0.2, 0.3, np.array([1.0, 2.0])
    total = sum(np.exp(log_likelihood(lam, p, np.array([a, b]), t, 1.0)) for a in range(25) for b in range(25))
    assert abs(total - 1.0) < 1e-9


@pytest.mark.parametrize("lam,p", [(0.05, 0.25), (0.05, 0.9), (5.0, 0.5), (5.0, 0.95)])
def test_gibbs_matches_exact_posterior(lam, p):
    Y, t = _data(lam, p, 600, 1)
    g = fit_zia(Y, t, track_length=L, method="gibbs", num_iterations=6000, seed=2)
    e = exact_posterior(Y, t, track_length=L)
    assert abs(g["p_mean"] - e["p_mean"]) < 0.1 * e["p_sd"]
    assert abs(g["lambda_mean"] - e["lambda_mean"]) < 0.005 * e["lambda_mean"]
    assert g["gr_p"] < 1.05 and g["gr_lambda"] < 1.05


def test_exact_method_with_a_long_open_cycle():
    """A record that ends with many empty inspections: lambda and p are coupled through the open cycle."""
    Y, t = _data(0.05, 0.6, 60, 3)
    Y = np.concatenate([Y, np.zeros(25, dtype=int)])
    t = np.concatenate([t, np.full(25, 5.0)])
    e = exact_posterior(Y, t, track_length=L)
    x = fit_zia(Y, t, track_length=L, method="exact", num_iterations=40_000, seed=4)
    g = fit_zia(Y, t, track_length=L, method="gibbs", num_iterations=40_000, seed=4)
    assert x["open_cycle_length"] >= 25
    for r in (x, g):
        assert abs(r["p_mean"] - e["p_mean"]) < 0.1 * e["p_sd"]
        assert abs(r["lambda_mean"] - e["lambda_mean"]) < 0.02 * e["lambda_mean"]


def test_no_defects_at_all():
    """Every inspection empty: the whole record is one open cycle and both methods must still run."""
    Y, t = np.zeros(12, dtype=int), np.full(12, 5.0)
    e = exact_posterior(Y, t, track_length=L)
    for method in ("exact", "gibbs"):
        r = fit_zia(Y, t, track_length=L, method=method, num_iterations=20_000, seed=5)
        assert abs(r["p_mean"] - e["p_mean"]) < 0.02
    assert p_mle(Y, t, L) == 0.5


def test_recovers_the_truth_on_a_long_record():
    Y, t = _data(5.0, 0.3, 3000, 6)
    r = fit_zia(Y, t, track_length=L, seed=7)
    assert r["p_ci_lower"] < 0.3 < r["p_ci_upper"]
    assert abs(r["lambda_mean"] - 5.0) < 0.05
    assert abs(p_mle(Y, t, L) - 0.3) < 0.03
