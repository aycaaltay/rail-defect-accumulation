"""
Model comparison on the same observed counts.

Every function works with the probability of the observed defects Y alone, with
the latent quantities (arrivals, missed defects, failed inspections) summed out
exactly. The values are therefore directly comparable between models.

loglik_*      log P(Y | parameters), for arrays of parameter values
log_evidence  log P(Y | model), with the parameters averaged over their prior;
              this penalises parameters the data do not support
"""

from math import lgamma, log

import numpy as np

from .bdap import _marginal_terms, _prepare
from .zia import _Design, _log_marginal_p, log_likelihood

__all__ = ["loglik_poisson", "loglik_bdap", "loglik_zia", "log_evidence"]


def _log_mean_exp(a):
    return float(a.max() + np.log(np.mean(np.exp(a - a.max()))))


def _log_factorials(Y):
    return sum(lgamma(int(y) + 1) for y in Y)


def loglik_poisson(Y, t, lam, track_length=1.0):
    """Every inspection perfect: Y_i ~ Poisson(lambda L t_i)."""
    Y, t = np.asarray(Y), np.asarray(t, dtype=float)
    lam = np.asarray(lam, dtype=float)
    return (Y.sum() * np.log(lam * track_length) + float(Y @ np.log(t))
            - lam * track_length * t.sum() - _log_factorials(Y))


def loglik_bdap(Y, t, perfect, lam, q, track_length=1.0):
    """BDA-P; with no perfect inspections this is BDA-U."""
    Y, t, perfect = _prepare(Y, t, perfect, None)
    lam, q = np.asarray(lam, dtype=float), np.asarray(q, dtype=float)
    s1, expo = _marginal_terms(Y, t, perfect, q)
    return Y.sum() * np.log(lam * track_length) + s1 - lam * track_length * expo - _log_factorials(Y)


def loglik_zia(Y, t, perfect, lam, p, track_length=1.0):
    d = _Design(Y, t, track_length, perfect)
    return np.array([log_likelihood(l, pi, d, None) for l, pi in zip(lam, p)])


def log_evidence(model, Y, t, perfect, alpha, beta, v1=1.0, v2=1.0, track_length=1.0, grid_size=4000):
    """
    Log marginal likelihood for model "poisson", "bdap" (also BDA-U) or "zia".
    (v1, v2) is the Beta prior on q for BDA-P and on p for ZIA.
    """
    Y, t, perfect = _prepare(Y, t, perfect, None)
    S = int(Y.sum())
    A = alpha + S
    const = alpha * log(beta) - lgamma(alpha) + lgamma(A) + S * log(track_length) - _log_factorials(Y)
    if model == "poisson":
        return const + float(Y @ np.log(t)) - A * log(beta + track_length * t.sum())
    x = (np.arange(grid_size) + 0.5) / grid_size
    const += lgamma(v1 + v2) - lgamma(v1) - lgamma(v2)       # Beta prior
    if model == "bdap":
        s1, expo = _marginal_terms(Y, t, perfect, x)
        terms = s1 - A * np.log(beta + track_length * expo) + (v1 - 1) * np.log(x) + (v2 - 1) * np.log1p(-x)
    elif model == "zia":
        d = _Design(Y, t, track_length, perfect)
        const += float(d.cycle_y @ np.log(d.cycle_time)) - A * log(beta + track_length * d.time_closed)
        terms = _log_marginal_p(d, x, alpha, beta, v1, v2)   # includes the Beta prior
    else:
        raise ValueError(f"unknown model: {model}")
    return const + _log_mean_exp(terms)
