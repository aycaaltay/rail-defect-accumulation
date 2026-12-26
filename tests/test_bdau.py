"""BDA-U: gradient, NUTS against the exact posterior, and the failing Gibbs sampler."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from railbayes.bdau import HAVE_NUMBA, LogPosterior, exact_posterior, fit_bdau  # noqa: E402
from railbayes.bdau_naive_gibbs import fit_bdau_naive_gibbs  # noqa: E402
from railbayes.simulate import simulate_inspections  # noqa: E402

L = 10.0


def _data(lam, q, t, seed):
    _, Y = simulate_inspections(lam * L, q, np.zeros(len(t), dtype=bool), t, np.random.default_rng(seed))
    return Y


@pytest.mark.parametrize("equal", [True, False])
def test_gradient_matches_finite_differences(equal):
    rng = np.random.default_rng(0)
    t = np.full(60, 5.0) if equal else rng.integers(2, 10, 60).astype(float)
    f = LogPosterior(_data(0.05, 0.4, t, 1), t, 2.0, 3.0, 1.5, 2.5, L)
    x, h = np.array([-2.7, 0.3]), 1e-6
    numeric = [(f(x + h * e)[0] - f(x - h * e)[0]) / (2 * h) for e in np.eye(2)]
    assert np.allclose(f(x)[1], numeric, rtol=1e-5)


def test_equal_and_general_paths_agree():
    t = np.full(80, 5.0)
    Y = _data(0.05, 0.3, t, 2)
    t2 = t.copy()
    t2[0] += 1e-12                                           # forces the general (convolution) path
    x = np.array([-3.0, -0.5])
    assert np.isclose(LogPosterior(Y, t, track_length=L)(x)[0], LogPosterior(Y, t2, track_length=L)(x)[0])


@pytest.mark.parametrize("lam,q,m", [(5.0, 0.5, 100), (5.0, 0.2, 300), (0.05, 0.5, 200)])
def test_nuts_matches_exact_posterior(lam, q, m):
    t = np.full(m, 5.0)
    Y = _data(lam, q, t, 3)
    n = fit_bdau(Y, t, track_length=L, num_iterations=4000, seed=7)
    e = exact_posterior(Y, t, track_length=L)
    assert abs(n["q_mean"] - e["q_mean"]) < 0.1 * e["q_sd"]
    assert abs(n["lambda_mean"] - e["lambda_mean"]) < 0.01 * e["lambda_mean"]
    assert n["gr_q"] < 1.05 and n["gr_lambda"] < 1.05
    assert n["ess_q"] > 500


def test_exact_method_and_unequal_intervals():
    rng = np.random.default_rng(4)
    t = rng.integers(2, 10, 150).astype(float)
    Y = _data(5.0, 0.4, t, 5)
    e = exact_posterior(Y, t, track_length=L)
    for method in ("exact", "nuts"):
        r = fit_bdau(Y, t, track_length=L, num_iterations=4000, method=method, seed=8)
        assert abs(r["q_mean"] - e["q_mean"]) < 0.1 * e["q_sd"]


def test_naive_gibbs_fails():
    """The standard Gibbs sampler ends far from the truth; NUTS does not."""
    t = np.full(300, 5.0)
    Y = _data(0.05, 0.5, t, 6)
    bad = fit_bdau_naive_gibbs(Y, t, track_length=L, num_iterations=4000, seed=9)
    assert bad["q_mean"] < 0.05 and bad["lambda_mean"] > 5 * 0.05
    good = fit_bdau(Y, t, track_length=L, num_iterations=4000, seed=9)
    assert abs(good["lambda_mean"] - 0.05) < 0.01


def test_numpy_nuts_matches_exact_posterior():
    """The fallback sampler used when numba is not installed."""
    t = np.full(100, 5.0)
    Y = _data(5.0, 0.5, t, 3)
    n = fit_bdau(Y, t, track_length=L, num_iterations=3000, seed=7, compiled=False)
    e = exact_posterior(Y, t, track_length=L)
    assert n["nuts_backend"] == "numpy"
    assert abs(n["q_mean"] - e["q_mean"]) < 0.1 * e["q_sd"]


@pytest.mark.skipif(not HAVE_NUMBA, reason="numba is not installed")
@pytest.mark.parametrize("equal", [True, False])
def test_compiled_log_posterior_matches_numpy(equal):
    from railbayes import _nuts_compiled

    rng = np.random.default_rng(0)
    t = np.full(60, 5.0) if equal else rng.integers(2, 10, 60).astype(float)
    Y = _data(0.05, 0.4, t, 1)
    f = LogPosterior(Y, t, 2.0, 3.0, 1.5, 2.5, L)
    for x in ([-2.7, 0.3], [-4.0, -3.0], [1.0, 4.0]):
        logp, grad = f(np.array(x))
        c = _nuts_compiled.log_posterior(x[0], x[1], Y.astype(float), t, float(Y.sum()), L, 2.0, 3.0, 1.5, 2.5)
        assert np.isclose(logp, c[0]) and np.allclose(grad, c[1:])
