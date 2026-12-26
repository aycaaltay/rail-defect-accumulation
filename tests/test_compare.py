"""Observed-data likelihoods against independent calculations."""

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from railbayes.compare import log_evidence, loglik_bdap, loglik_poisson, loglik_zia  # noqa: E402
from railbayes.zia import exact_posterior, fit_zia  # noqa: E402

Y = np.array([0, 2, 0, 0, 3, 0, 0])
T = np.array([4.0, 3.0, 1.0, 6.0, 2.0, 5.0, 7.0])
PERFECT = np.array([0, 0, 0, 1, 0, 0, 0], dtype=bool)
L = 2.0


def brute_force_likelihood(Y, t, perfect, rate, p):
    """Sum over every worked/missed pattern, straight from the model definition."""
    total = 0.0
    for worked in itertools.product([0, 1], repeat=len(Y)):
        prob, days = 1.0, 0.0
        for y, ti, perf, w in zip(Y, t, perfect, worked):
            days += ti
            if perf and not w:
                prob = 0.0
            elif not perf:
                prob *= (1 - p) if w else p
            if w:
                mu = rate * days
                prob *= math.exp(-mu) * mu ** y / math.factorial(y)
                days = 0.0
            elif y > 0:
                prob = 0.0
            if prob == 0.0:
                break
        total += prob
    return total


def brute_force_bdap(Y, t, perfect, rate, q, nmax=40):
    """Forward recursion on the number of defects present."""
    state = np.zeros(nmax + 1)
    state[0] = 1.0
    for y, ti, perf in zip(Y, t, perfect):
        mu = rate * ti
        arrivals = np.array([math.exp(-mu) * mu ** n / math.factorial(n) for n in range(nmax + 1)])
        present = np.convolve(state, arrivals)[:nmax + 1]
        qi = 1.0 if perf else q
        state = np.zeros(nmax + 1)
        for x in range(y, nmax + 1):
            state[x - y] = present[x] * math.comb(x, y) * qi ** y * (1 - qi) ** (x - y)
    return state.sum()


def test_zia_likelihood():
    for lam, p in [(0.05, 0.2), (0.2, 0.7)]:
        exact = math.log(brute_force_likelihood(Y, T, PERFECT, lam * L, p))
        assert loglik_zia(Y, T, PERFECT, [lam], [p], L)[0] == pytest.approx(exact, abs=1e-8)


def test_bdap_likelihood():
    for lam, q in [(0.05, 0.2), (0.2, 0.7)]:
        exact = math.log(brute_force_bdap(Y, T, PERFECT, lam * L, q))
        assert loglik_bdap(Y, T, PERFECT, [lam], [q], L)[0] == pytest.approx(exact, abs=1e-8)


def test_all_perfect_is_poisson():
    everything = np.ones(len(Y), dtype=bool)
    base = loglik_poisson(Y, T, [0.1], L)[0]
    assert loglik_bdap(Y, T, everything, [0.1], [0.4], L)[0] == pytest.approx(base)
    assert loglik_zia(Y, T, everything, [0.1], [0.4], L)[0] == pytest.approx(base)


@pytest.mark.parametrize("model", ["poisson", "bdap", "zia"])
def test_evidence_by_quadrature(model):
    a, b, v1, v2 = 1.5, 3.0, 2.0, 1.5
    lam = (np.arange(1500) + 0.5) / 1500 * 4.0
    x = (np.arange(200) + 0.5) / 200
    prior_lam = b ** a / math.gamma(a) * lam ** (a - 1) * np.exp(-b * lam) * 4.0 / 1500
    prior_x = x ** (v1 - 1) * (1 - x) ** (v2 - 1) * math.gamma(v1 + v2) / math.gamma(v1) / math.gamma(v2) / 200
    total = 0.0
    if model == "poisson":
        total = (np.exp(loglik_poisson(Y, T, lam, L)) * prior_lam).sum()
    else:
        f = loglik_bdap if model == "bdap" else loglik_zia
        for xi, w in zip(x, prior_x):
            total += w * (np.exp(f(Y, T, PERFECT, lam, np.full_like(lam, xi), L)) * prior_lam).sum()
    assert log_evidence(model, Y, T, PERFECT, a, b, v1, v2, L) == pytest.approx(math.log(total), abs=2e-3)


@pytest.mark.parametrize("counts,perfect", [
    ([0, 2, 0, 0, 3, 0, 1], [0, 0, 0, 1, 0, 0, 0]),          # perfect inspection that finds nothing
    ([1, 0, 0, 4, 0, 0, 0], [0, 0, 0, 1, 0, 1, 0]),          # ... that finds defects, then an open cycle
])
def test_zia_with_perfect_inspections(counts, perfect):
    """Both ZIA methods against a posterior built by enumerating every worked/missed pattern."""
    counts, perfect = np.array(counts), np.array(perfect, dtype=bool)
    a, b, u1, u2 = 1.5, 3.0, 2.0, 1.5
    lam, p = (np.arange(400) + 0.5) / 400 * 2.0, (np.arange(100) + 0.5) / 100
    post = np.array([[brute_force_likelihood(counts, T, perfect, l * L, pi) for pi in p] for l in lam])
    post *= (lam ** (a - 1) * np.exp(-b * lam))[:, None] * p ** (u1 - 1) * (1 - p) ** (u2 - 1)
    post /= post.sum()
    lam_mean, p_mean = (post.sum(1) * lam).sum(), (post.sum(0) * p).sum()
    e = exact_posterior(counts, T, a, b, u1, u2, L, perfect=perfect)
    assert e["lambda_mean"] == pytest.approx(lam_mean, rel=2e-3) and e["p_mean"] == pytest.approx(p_mean, rel=2e-3)
    for method in ("exact", "gibbs"):
        r = fit_zia(counts, T, a, b, u1, u2, L, method=method, num_iterations=40_000, seed=1, perfect=perfect)
        assert r["lambda_mean"] == pytest.approx(lam_mean, rel=0.02) and r["p_mean"] == pytest.approx(p_mean, rel=0.02)
