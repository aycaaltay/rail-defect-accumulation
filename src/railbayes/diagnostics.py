"""MCMC convergence diagnostics shared by all samplers."""

import numpy as np


def gelman_rubin(chains):
    """
    Potential scale reduction factor (Gelman & Rubin, 1992).

    chains : array of shape (num_chains, num_draws), post burn-in.
    Returns nan when the chains have no within-chain variance.
    """
    chains = np.asarray(chains, dtype=float)
    m, n = chains.shape
    W = np.mean(np.var(chains, axis=1, ddof=1))
    if not np.isfinite(W) or W == 0:
        return float("nan")
    B = n * np.var(np.mean(chains, axis=1), ddof=1)
    var_plus = (n - 1) / n * W + B / n
    return float(np.sqrt(var_plus / W))


def effective_sample_size(chains):
    """
    Effective number of independent draws, summed over chains.

    Uses the autocorrelation of each chain up to the first lag where the sum
    of two consecutive autocorrelations turns negative (Geyer, 1992).
    """
    chains = np.atleast_2d(np.asarray(chains, dtype=float))
    total = 0.0
    for x in chains:
        n = len(x)
        x = x - x.mean()
        if not np.any(x):
            continue
        f = np.fft.rfft(x, 2 * n)
        acf = np.fft.irfft(f * np.conj(f))[:n]
        acf /= acf[0]
        pairs = acf[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1)
        stop = np.flatnonzero(pairs <= 0)
        k = stop[0] if len(stop) else len(pairs)
        tau = max(-1.0 + 2.0 * pairs[:k].sum(), 1.0)
        total += n / tau
    return float(total)
