"""
ZIA: Zero-Inflated Accumulation model (all-or-nothing inspections).

Model (paper, Sections 2.1 and 3.1)
-----------------------------------
Defects arrive as a Poisson process with rate lambda per day per km on a track
of length L. Each inspection is zero-inflated with probability p: it then
finds nothing and the defects stay on the track. Otherwise it finds every
defect present and the track is clean again.

A defect-returning inspection (Y_i > 0) is therefore certainly perfect and
closes an inspection cycle. Within a closed cycle of m inspections that ends
with y defects, the only thing not observed is k, the interval in which the
first defect arrived: the inspections k, ..., m-1 saw defects on the track
and missed them (zero-inflated), while those before k saw a clean track and
say nothing about p. Given the cycle total y, the y arrival times are
independent and spread in proportion to the interval lengths, so

    P(k | y) ∝ p^(m-k) * [ (T_k / T_1)^y - (T_{k+1} / T_1)^y ],     T_k = t_k + ... + t_m.

An open cycle (inspections after the last defect-returning one, all with
Y = 0) either had no arrival at all or had its first arrival in some interval
k and was missed by every inspection from k on.

Inspections known to be perfect (ultrasound) can be marked with the optional
mask `perfect`. Such an inspection always closes a cycle, also when it finds
nothing (then no defect arrived during the cycle), and it does not count as a
success for p.

Priors: lambda ~ Gamma(alpha, beta) (shape, rate), p ~ Beta(u1, u2).

Fitting methods
---------------
"gibbs"  Data augmentation as in Algorithm 1, with the latent quantities drawn
         from their exact conditional distributions:
             k_c for every closed cycle, and (k, arrivals) for the open cycle;
             p      ~ Beta (u1 + number of zero-inflated inspections with
                            defects on the track, u2 + number of closed cycles)   (Eq. 16)
                            (cycles closed by a known perfect inspection are not counted)
             lambda ~ Gamma(alpha + arrivals, beta + L * sum(t))                  (Eq. 15)
         The open cycle adds to the exponent of p only when it exists and holds
         defects (the fixed "+1" in Eq. 12 is not applied otherwise).
"exact"  The latent quantities and lambda integrate out analytically, which
         leaves a one-dimensional posterior for p. Draws are independent.

`log_likelihood` gives the exact marginal log-likelihood log P(Y | lambda, p).
"""

import numpy as np
from math import lgamma

from .diagnostics import effective_sample_size, gelman_rubin

__all__ = ["fit_zia", "exact_posterior", "log_likelihood", "p_mle"]

_trapz = getattr(np, "trapezoid", None) or np.trapz   # renamed in numpy 2


# =============================================================================
# Cycles
# =============================================================================

class _Design:
    """Cycle structure of one inspection record; everything that does not depend on (lambda, p)."""

    def __init__(self, Y, t, track_length, perfect=None):
        Y = np.asarray(Y)
        if np.any(Y < 0) or not np.all(np.equal(np.mod(Y, 1), 0)):
            raise ValueError("Y must hold non-negative integer counts")
        t = np.asarray(t, dtype=float)
        if t.shape != Y.shape or np.any(t <= 0):
            raise ValueError("t must match Y in length and be strictly positive")
        Y = Y.astype(np.int64)
        self.L = float(track_length)
        self.m = len(Y)
        perfect = np.zeros(len(Y), dtype=bool) if perfect is None else np.asarray(perfect, dtype=bool)
        if perfect.shape != Y.shape:
            raise ValueError("perfect must match Y in length")
        closing = np.flatnonzero((Y > 0) | perfect)          # inspections that end a closed cycle
        self.n_closed = len(closing)
        self.mu = int(np.sum((Y > 0) & ~perfect))            # those that tell us the inspection worked
        self.sum_Y = int(Y.sum())
        open_start = int(closing[-1]) + 1 if self.n_closed else 0
        self.time_closed = float(t[:open_start].sum())
        self.time_all = float(t.sum())

        # Closed cycles with at least two inspections: weights of k, stored by
        # d = m - k, the number of zero-inflated inspections (d = 0, ..., m-1).
        starts = np.concatenate(([0], closing[:-1] + 1)) if self.n_closed else np.zeros(0, dtype=int)
        self.cycle_len = (closing - starts + 1) if self.n_closed else np.zeros(0, dtype=int)
        self.cycle_y = Y[closing]
        self.cycle_time = np.array([t[s:e + 1].sum() for s, e in zip(starts, closing)])
        multi = [(s, e) for s, e in zip(starts, closing) if e > s]
        d_max = max((e - s + 1 for s, e in multi), default=1)
        self.W = np.zeros((len(multi), d_max))
        for row, (s, e) in enumerate(multi):
            T = np.cumsum(t[s:e + 1][::-1])[::-1]            # T_k, k = 1..m
            with np.errstate(divide="ignore"):
                powers = np.exp(Y[e] * np.log(T / T[0]))     # (T_k / T_1)^y
            w = powers - np.append(powers[1:], 0.0)          # by k = 1..m; sums to 1
            self.W[row, :len(w)] = w[::-1]                   # by d = m - k
        self.d = np.arange(d_max)

        # Open cycle
        self.open_t = t[open_start:]
        self.open_len = len(self.open_t)
        self.open_C = np.concatenate(([0.0], np.cumsum(self.open_t)))   # C_0 = 0, ..., C_mo


# =============================================================================
# Exact marginal likelihood
# =============================================================================

def log_likelihood(lam, p, Y, t, track_length=1.0, perfect=None):
    """
    Exact log P(Y | lambda, p), with the latent arrivals and zero-inflation
    indicators summed out (the product over cycles of Eqs. 9-10, summed over k).
    """
    d = Y if isinstance(Y, _Design) else _Design(Y, t, track_length, perfect)
    rate = lam * d.L
    ll = d.mu * np.log1p(-p) if d.mu else 0.0
    for y, T in zip(d.cycle_y, d.cycle_time):
        ll += -rate * T + y * np.log(rate * T) - lgamma(y + 1)
    if len(d.W):
        ll += np.log(d.W @ p ** d.d).sum()
    if d.open_len:
        C, mo = d.open_C, d.open_len
        k = np.arange(1, mo + 1)
        ll += np.log(np.exp(-rate * C[mo])
                     + np.sum(np.exp(-rate * C[k - 1]) * -np.expm1(-rate * d.open_t) * p ** (mo - k + 1)))
    return float(ll)


def _open_terms(d, A, B):
    """
    Open cycle with lambda integrated against Gamma(A, B), relative to B^-A:
    rho_j = (B / (B + L C_j))^A. Weight of "no arrival" is rho_mo; weight of
    "first arrival in interval k" is p^(mo-k+1) * (rho_{k-1} - rho_k).
    Returns (rho, coefficients by power of p, rates B + L C_j).
    """
    rates = B + d.L * d.open_C
    rho = np.exp(A * np.log(B / rates))
    coef = np.zeros(d.open_len + 1)                          # coef[e] multiplies p^e
    k = np.arange(1, d.open_len + 1)
    coef[d.open_len - k + 1] = rho[k - 1] - rho[k]
    coef[0] = rho[d.open_len]
    return rho, coef, rates


def _log_marginal_p(d, ps, alpha, beta, u1, u2):
    """log p(p | Y) up to a constant on the grid `ps`, with lambda integrated out."""
    logp = (u1 - 1) * np.log(ps) + (u2 - 1) * np.log1p(-ps) + d.mu * np.log1p(-ps)
    with np.errstate(divide="ignore"):                       # log(0) = -inf where the density underflows
        for row in d.W:                                      # sum_d w_d p^d by Horner's rule
            n = int(np.flatnonzero(row)[-1]) + 1 if np.any(row) else 1
            acc = np.zeros_like(ps)
            for w in row[:n][::-1]:
                acc = acc * ps + w
            logp += np.log(acc)
        if d.open_len:
            _, coef, _ = _open_terms(d, alpha + d.sum_Y, beta + d.L * d.time_closed)
            acc = np.zeros_like(ps)
            for c in coef[::-1]:
                acc = acc * ps + c
            logp += np.log(acc)
    return logp


def _grid(d, alpha, beta, u1, u2, grid_size=2001):
    """Posterior density of p on a grid that zooms in on the region holding the mass."""
    coarse = np.linspace(1e-6, 1.0 - 1e-6, 1025)
    lp = _log_marginal_p(d, coarse, alpha, beta, u1, u2)
    inside = np.flatnonzero(lp >= lp.max() - 35.0)
    lo = coarse[max(inside[0] - 1, 0)]
    hi = coarse[min(inside[-1] + 1, len(coarse) - 1)]
    ps = np.linspace(lo, hi, grid_size)
    lp = _log_marginal_p(d, ps, alpha, beta, u1, u2)
    dens = np.exp(lp - lp.max())
    dens /= _trapz(dens, ps)
    cdf = np.concatenate([[0.0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(ps))])
    return ps, dens, cdf / cdf[-1]


def _lambda_mean_given_p(d, ps, A, B):
    """E[lambda | p, Y]: a Gamma(A, B) mean without an open cycle, a mixture over k with one."""
    if not d.open_len:
        return np.full_like(ps, A / B)
    rho, coef, rates = _open_terms(d, A, B)
    num_coef = np.zeros_like(coef)
    k = np.arange(1, d.open_len + 1)
    num_coef[d.open_len - k + 1] = A * (rho[k - 1] / rates[k - 1] - rho[k] / rates[k])
    num_coef[0] = A * rho[d.open_len] / rates[d.open_len]
    num = np.polyval(num_coef[::-1], ps)
    return num / np.polyval(coef[::-1], ps)


def exact_posterior(Y, t, alpha=1.0, beta=1.0, u1=1.0, u2=1.0, track_length=1.0, grid_size=2001,
                    perfect=None):
    """
    Exact posterior of p on a grid and the posterior mean of lambda.

    Closed cycles separate the two parameters: each contributes
    (1-p) * sum_k p^(m-k) w_k for p and e^(-lambda L T) lambda^y for lambda.
    Without an open cycle, lambda | Y ~ Gamma(alpha + sum Y, beta + L sum t) exactly.
    """
    d = _Design(Y, t, track_length, perfect)
    ps, dens, cdf = _grid(d, alpha, beta, u1, u2, grid_size)
    A, B = alpha + d.sum_Y, beta + d.L * d.time_closed
    p_mean = float(_trapz(ps * dens, ps))
    return {
        "grid": ps,
        "density": dens,
        "p_mean": p_mean,
        "p_sd": float(np.sqrt(_trapz((ps - p_mean) ** 2 * dens, ps))),
        "p_ci_lower": float(np.interp(0.025, cdf, ps)),
        "p_ci_upper": float(np.interp(0.975, cdf, ps)),
        "lambda_mean": float(_trapz(dens * _lambda_mean_given_p(d, ps, A, B), ps)),
    }


def p_mle(Y, t, track_length=1.0, perfect=None):
    """Maximum-likelihood estimate of p (lambda integrated under a near-flat prior), on a grid."""
    d = _Design(Y, t, track_length, perfect)
    if d.mu == 0:
        return 0.5
    ps = np.linspace(0.001, 0.999, 999)
    return float(ps[np.argmax(_log_marginal_p(d, ps, 1e-4, 1e-4, 1.0, 1.0))])


# =============================================================================
# Samplers
# =============================================================================

def _zero_truncated_poisson(rate, rng):
    """Poisson(rate) conditioned on being at least 1: first event time, then the rest."""
    first = -np.log1p(-rng.random() * -np.expm1(-rate))
    return 1 + rng.poisson(max(rate - first, 0.0))


def _gibbs_chain(d, alpha, beta, u1, u2, num_iterations, rng):
    lam = rng.gamma(alpha + d.sum_Y, 1.0 / (beta + d.L * d.time_closed))
    p = rng.uniform(0.05, 0.95)                              # over-dispersed start for R-hat
    n_multi = len(d.W)
    k_open = np.arange(1, d.open_len + 1)
    out = np.empty((6, num_iterations))                      # lam, p, a, b, w1, w2

    for it in range(num_iterations):
        missed = 0
        if n_multi:                                          # k for every closed cycle
            cum = np.cumsum(d.W * p ** d.d, axis=1)
            u = rng.random(n_multi) * cum[:, -1]
            missed = int((cum < u[:, None]).sum())

        arrivals_open = 0
        if d.open_len:                                       # open cycle: none, or first arrival in k
            rate = lam * d.L
            w = np.empty(d.open_len + 1)
            w[0] = np.exp(-rate * d.open_C[-1])
            w[1:] = (np.exp(-rate * d.open_C[:-1]) * -np.expm1(-rate * d.open_t)
                     * p ** (d.open_len - k_open + 1))
            k = int(np.searchsorted(np.cumsum(w), rng.random() * w.sum()))
            if k >= 1:
                missed += d.open_len - k + 1
                arrivals_open = (_zero_truncated_poisson(rate * d.open_t[k - 1], rng)
                                 + rng.poisson(rate * (d.open_C[-1] - d.open_C[k])))

        a, b = alpha + d.sum_Y + arrivals_open, beta + d.L * d.time_all
        w1, w2 = u1 + missed, u2 + d.mu
        lam = rng.gamma(a, 1.0 / b)
        p = rng.beta(w1, w2)
        out[:, it] = lam, p, a, b, w1, w2
    return out


def _exact_draws(d, alpha, beta, u1, u2, shape, rng):
    """Independent draws of (lambda, p) from the exact posterior, plus the Gamma rate used for lambda."""
    ps, _, cdf = _grid(d, alpha, beta, u1, u2)
    p = np.interp(rng.random(shape), cdf, ps)
    A, B = alpha + d.sum_Y, beta + d.L * d.time_closed
    if not d.open_len:
        return rng.gamma(A, 1.0 / B, size=shape), p, np.full(shape, B)

    # Open cycle: draw k given p (lambda integrated), then lambda given k.
    rho, _, rates = _open_terms(d, A, B)
    mo = d.open_len
    kk = np.arange(1, mo + 1)
    flat = p.ravel()
    w = np.empty((flat.size, mo + 1))
    w[:, 0] = rho[mo]
    w[:, 1:] = flat[:, None] ** (mo - kk + 1) * (rho[kk - 1] - rho[kk])
    cum = np.cumsum(w, axis=1)
    k = (cum < (rng.random(flat.size) * cum[:, -1])[:, None]).sum(axis=1)

    rate = np.where(k == 0, rates[mo], rates[np.maximum(k, 1) - 1])
    lam = rng.gamma(A, 1.0 / rate)
    # For k >= 1 the density is Gamma(A, rate) * (1 - exp(-lambda L t_k)): rejection sampling.
    pending = np.flatnonzero(k >= 1)
    step = d.L * d.open_t[np.maximum(k, 1) - 1]
    for _ in range(200):
        if not pending.size:
            break
        accept = rng.random(pending.size) < -np.expm1(-lam[pending] * step[pending])
        pending = pending[~accept]
        lam[pending] = rng.gamma(A, 1.0 / rate[pending])
    if pending.size:                                         # almost no arrivals are plausible: one arrival dominates
        lam[pending] = rng.gamma(A + 1.0, 1.0 / (rate[pending] + step[pending]))
    return lam.reshape(shape), p, rate.reshape(shape)


def fit_zia(Y, t, alpha=1.0, beta=1.0, u1=1.0, u2=1.0, track_length=1.0,
            method="exact", num_chains=2, num_iterations=10_000, burn_in=0.4, seed=None, perfect=None):
    """
    Fit the ZIA model.

    Y, t          observed defects and interval length (days) per inspection
    alpha, beta   Gamma prior on lambda (shape, rate), per day per km
    u1, u2        Beta prior on the zero-inflation probability p
    track_length  L in km
    method        "exact" (independent draws) or "gibbs" (Algorithm 1)
    burn_in       fraction of each chain discarded (Gibbs)
    seed          int or numpy SeedSequence; chains get independent streams
    perfect       optional boolean mask of inspections known to be perfect

    Both methods return num_chains * (1 - burn_in) * num_iterations draws, with
    posterior means, 95% credible intervals, posterior hyper-parameters
    (alpha, beta, u1, u2), Gelman-Rubin statistics and effective sample sizes.
    For the Gibbs sampler the hyper-parameters are averages over iterations;
    for the exact method u1, u2 are the Beta distribution with the same mean
    and variance as the posterior of p.
    """
    if method not in ("exact", "gibbs"):
        raise ValueError("method must be 'exact' or 'gibbs'")
    d = _Design(Y, t, track_length, perfect)
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    keep = num_iterations - int(round(num_iterations * burn_in))

    if method == "gibbs":
        draws = np.stack([_gibbs_chain(d, alpha, beta, u1, u2, num_iterations, np.random.default_rng(s))[:, -keep:]
                          for s in ss.spawn(num_chains)])
        lam, p = draws[:, 0], draws[:, 1]
        hyper = [float(draws[:, i].mean()) for i in (2, 3, 4, 5)]
    else:
        lam, p, rate = _exact_draws(d, alpha, beta, u1, u2, (num_chains, keep), np.random.default_rng(ss))
        mean, var = p.mean(), p.var()
        nu = mean * (1 - mean) / var - 1 if var > 0 else np.nan
        hyper = [float(alpha + d.sum_Y), float(rate.mean()), float(mean * nu), float((1 - mean) * nu)]

    return {
        "lambda_mean": float(lam.mean()),
        "lambda_ci_lower": float(np.percentile(lam, 2.5)),
        "lambda_ci_upper": float(np.percentile(lam, 97.5)),
        "p_mean": float(p.mean()),
        "p_ci_lower": float(np.percentile(p, 2.5)),
        "p_ci_upper": float(np.percentile(p, 97.5)),
        "alpha": hyper[0], "beta": hyper[1], "u1": hyper[2], "u2": hyper[3],
        "gr_lambda": gelman_rubin(lam) if num_chains > 1 else float("nan"),
        "gr_p": gelman_rubin(p) if num_chains > 1 else float("nan"),
        "ess_lambda": effective_sample_size(lam),
        "ess_p": effective_sample_size(p),
        "method": method,
        "n_closed_cycles": d.n_closed,
        "open_cycle_length": d.open_len,
        "chains_lambda": lam,
        "chains_p": p,
    }
