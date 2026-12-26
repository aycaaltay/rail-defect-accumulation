import numpy as np

from railbayes import poisson
from railbayes.diagnostics import gelman_rubin


def test_mh_matches_gamma_posterior():
    rng = np.random.default_rng(1)
    Y = np.array([0, 2, 0, 7, 25, 0, 9])
    t = np.array([7.0, 4, 30, 12, 25, 51, 40])
    L = 24.4
    exact = poisson.exact_posterior(Y, t, 1.0, 1.0, L)
    sd = np.sqrt(exact["shape"]) / exact["rate"]
    chains, rates = [], []
    for start in (0.2, 1.0, 5.0):
        draws, acc = poisson.mh_chain(Y, t, 1.0, 1.0, L, 40_000, rng, start=start * exact["lambda_mean"])
        chains.append(draws[24_000:])
        rates.append(acc)
    kept = np.concatenate(chains)
    assert abs(kept.mean() - exact["lambda_mean"]) < 0.05 * sd
    assert abs(kept.std() - sd) < 0.05 * sd
    assert gelman_rubin(np.stack(chains)) < 1.01
    assert all(0.3 < r < 0.6 for r in rates)


def test_log_posterior_is_gamma_kernel():
    Y, t, L = np.array([1, 0, 3]), np.array([5.0, 6, 7]), 2.0
    e = poisson.exact_posterior(Y, t, 2.0, 3.0, L)
    lam = np.array([0.05, 0.1, 0.3])
    ref = (e["shape"] - 1) * np.log(lam) - e["rate"] * lam
    got = poisson.log_posterior(lam, Y, t, 2.0, 3.0, L)
    assert np.allclose(got - got[0], ref - ref[0])
