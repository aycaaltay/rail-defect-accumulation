"""Both fitting methods must reproduce the exact posterior (latents integrated out)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from railbayes.bdap import exact_posterior, fit_bdap, periodic_perfect, q_mle  # noqa: E402
from railbayes.simulate import simulate_inspections  # noqa: E402


def _data(rate, q, perfect, t, seed):
    _, Y = simulate_inspections(rate, q, perfect, t, np.random.default_rng(seed))
    return Y


def _check(Y, t, perfect, L=1.0, method="gibbs", **prior):
    g = fit_bdap(Y, t, perfect, track_length=L, num_iterations=6000, seed=11, method=method, **prior)
    e = exact_posterior(Y, t, perfect, track_length=L, **prior)
    tol = 0.12 * e["q_sd"] + 1e-4
    assert abs(g["q_mean"] - e["q_mean"]) < tol
    assert abs(g["q_ci_lower"] - e["q_ci_lower"]) < 3 * tol
    assert abs(g["q_ci_upper"] - e["q_ci_upper"]) < 3 * tol
    assert abs(g["lambda_mean"] - e["lambda_mean"]) < 0.01 * e["lambda_mean"]
    assert g["gr_q"] < 1.05 and g["gr_lambda"] < 1.05
    return g, e


@pytest.mark.parametrize("rate,q,r", [(2.5 / 5, 0.3, 6), (2.5 / 5, 0.8, 6), (250 / 5, 0.5, 8), (2.5 / 5, 0.5, 2)])
def test_complete_cycles_match_exact(rate, q, r):
    m = 50 * r
    t = np.full(m, 5.0)
    perfect = periodic_perfect(m, r)
    _check(_data(rate, q, perfect, t, 1), t, perfect)


def test_open_tail_matches_exact():
    m, r = 304, 6                                            # 4 inspections after the last perfect one
    t = np.full(m, 5.0)
    perfect = periodic_perfect(m, r)
    g, _ = _check(_data(0.5, 0.5, perfect, t, 2), t, perfect)
    assert g["n_tail"] == 4


@pytest.mark.parametrize("rate,q,m,r", [(0.5, 0.4, 130, 100), (0.5, 0.5, 1000, 300), (50.0, 0.9, 1000, 300),
                                         (50.0, 0.5, 1000, 6), (0.5, 0.2, 1000, 2)])
def test_exact_method_matches_grid(rate, q, m, r):
    """Includes large r, where the Gibbs sampler would need far longer chains."""
    t = np.full(m, 5.0)
    perfect = periodic_perfect(m, r)
    _check(_data(rate, q, perfect, t, 3), t, perfect, L=10.0, method="exact")


def test_gibbs_tail_and_track_length():
    m, r = 250, 20                                           # 12 cycles + a 10-inspection tail
    t = np.full(m, 5.0)
    perfect = periodic_perfect(m, r)
    _check(_data(0.05 * 10, 0.4, perfect, t, 3), t, perfect, L=10.0)


def test_irregular_perfect_and_unequal_intervals():
    rng = np.random.default_rng(4)
    m = 240
    t = rng.integers(2, 10, m).astype(float)
    perfect = rng.random(m) < 0.15
    _check(_data(0.6, 0.6, perfect, t, 5), t, perfect, alpha=2.0, beta=3.0, v1=2.0, v2=2.0)


def test_same_seed_same_result():
    t = np.full(120, 5.0)
    perfect = periodic_perfect(120, 6)
    Y = _data(0.5, 0.5, perfect, t, 6)
    for method in ("exact", "gibbs"):
        a = fit_bdap(Y, t, perfect, num_iterations=500, seed=3, method=method)
        b = fit_bdap(Y, t, perfect, num_iterations=500, seed=3, method=method)
        assert a["q_mean"] == b["q_mean"] and a["lambda_mean"] == b["lambda_mean"]


def test_q_mle_recovers_q():
    m, r = 3000, 6
    t = np.full(m, 5.0)
    perfect = periodic_perfect(m, r)
    assert abs(q_mle(_data(50.0, 0.35, perfect, t, 7), t, perfect) - 0.35) < 0.01


def test_fast_path_agrees_with_general_path():
    """Equal intervals use a pooled fast path; nudging one interval forces the general one."""
    m, r = 400, 40
    t = np.full(m, 5.0)
    perfect = periodic_perfect(m, r)
    Y = _data(2.0, 0.3, perfect, t, 8)
    t2 = t.copy()
    t2[0] += 1e-9
    fast = fit_bdap(Y, t, perfect, num_iterations=20000, seed=5, method="gibbs")
    general = fit_bdap(Y, t2, perfect, num_iterations=20000, seed=5, method="gibbs")
    e = exact_posterior(Y, t, perfect)
    for g in (fast, general):
        assert abs(g["q_mean"] - e["q_mean"]) < 0.15 * e["q_sd"]
