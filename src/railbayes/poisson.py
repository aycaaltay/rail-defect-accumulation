"""
Baseline Poisson model: every inspection is perfect, Y_i ~ Poisson(lambda L t_i).

With a Gamma(alpha, beta) prior the posterior of lambda is
Gamma(alpha + sum Y, beta + L sum t) (see exact_posterior). mh_chain samples
the same posterior by random-walk Metropolis-Hastings on log(lambda), so that
it can be diagnosed in the same way as the Gibbs samplers of ZIA and BDA-P.
"""

import numpy as np

__all__ = ["exact_posterior", "log_posterior", "mh_chain"]


def exact_posterior(Y, t, alpha=1.0, beta=1.0, track_length=1.0):
    """Shape and rate of the Gamma posterior of lambda, and its mean."""
    shape = alpha + float(np.sum(Y))
    rate = beta + track_length * float(np.sum(t))
    return {"shape": shape, "rate": rate, "lambda_mean": shape / rate}


def log_posterior(lam, Y, t, alpha=1.0, beta=1.0, track_length=1.0):
    """Unnormalised log posterior density of lambda (> 0)."""
    Y, t = np.asarray(Y), np.asarray(t, dtype=float)
    return ((alpha - 1.0 + Y.sum()) * np.log(lam)
            - lam * (beta + track_length * t.sum()))


def mh_chain(Y, t, alpha=1.0, beta=1.0, track_length=1.0, iterations=10_000,
             rng=None, start=None, burn_in=0.6, target=0.44):
    """
    Random-walk Metropolis-Hastings on theta = log(lambda).

    The proposal is theta' = theta + step * N(0, 1), accepted with probability
    min(1, exp(logpost(lambda') - logpost(lambda) + theta' - theta)); the last
    term is the Jacobian of the log transform. During the first burn_in
    fraction of the iterations the step is adapted towards an acceptance rate
    of `target` (0.44 is optimal in one dimension); it is then held fixed, so
    the draws kept after burn-in come from a valid Markov chain.

    Returns (draws of lambda, acceptance rate after burn-in).
    """
    rng = np.random.default_rng() if rng is None else rng
    Y, t = np.asarray(Y), np.asarray(t, dtype=float)
    a = alpha - 1.0 + float(Y.sum())
    b = beta + track_length * float(t.sum())
    if start is None:
        start = (float(Y.sum()) + 0.5) / (track_length * float(t.sum()))
    theta = np.log(start)
    lp = a * theta - b * np.exp(theta) + theta
    step, adapt_until = 1.0, int(iterations * burn_in)
    draws = np.empty(iterations)
    accepted_kept = 0
    for i in range(iterations):
        prop = theta + step * rng.standard_normal()
        lp_prop = a * prop - b * np.exp(prop) + prop
        accept = np.log(rng.random()) < lp_prop - lp
        if accept:
            theta, lp = prop, lp_prop
        if i < adapt_until:
            step *= np.exp((float(accept) - target) / np.sqrt(i + 1.0))
        elif accept:
            accepted_kept += 1
        draws[i] = np.exp(theta)
    kept = iterations - adapt_until
    return draws, (accepted_kept / kept if kept else float("nan"))
