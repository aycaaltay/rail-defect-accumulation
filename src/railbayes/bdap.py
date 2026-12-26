"""
BDA-P: Binomial Defect Accumulation with Perfect inspections as guideposts.

Model (paper, Sections 2.2 and 3.2)
-----------------------------------
Defects arrive as a Poisson process with rate lambda per day per km on a track
of length L. A walking (imperfect) inspection finds each defect present with
probability q, independently; missed defects stay on the track. A perfect
(ultrasound) inspection finds everything and resets the track.

Priors: lambda ~ Gamma(alpha, beta) (shape, rate), q ~ Beta(v1, v2).

Sampler
-------
Data augmentation on the arrival interval of every *detected* defect. A defect
found at inspection j arrived `lag` intervals earlier (lag = 0, 1, ..., back to
the last perfect inspection) with probability proportional to

    t[j - lag] * (1 - q) ** lag,

which follows from Poisson thinning and from conditioning independent Poisson
counts on their sum. Each such defect was missed exactly `lag` times, so

    q | latents      ~ Beta (v1 + #finds at imperfect inspections, v2 + #misses)
    lambda | latents ~ Gamma(alpha + #arrivals, beta + L * sum(t)).

Remaining-defect counts are therefore non-negative by construction. Inspections
after the last perfect one (an open tail) are handled the same way, plus a
Poisson draw for defects still undetected when the data end.

`q_update="paper"` reproduces Eq. 19 of the submitted manuscript (only the
inspection just before each perfect one informs q) for comparison.

Exact method
------------
The latent variables and lambda can be integrated out analytically, which
leaves a one-dimensional posterior for q (see `exact_posterior`). With
method="exact", `fit_bdap` draws q from that posterior by inverse CDF and then
lambda | q from its Gamma distribution. The draws are independent, so there is
no burn-in and no convergence question.

The Gibbs sampler targets the same posterior but mixes slowly when perfect
inspections are rare (large r): most detected defects then have an unknown
arrival time, and q moves in small steps. Check R-hat before using its output
for r above about 20.

Perfect inspections do not have to be periodic: pass any boolean mask.
"""

import numpy as np

from .diagnostics import gelman_rubin

__all__ = ["periodic_perfect", "fit_bdap", "exact_posterior", "q_mle"]

_trapz = getattr(np, "trapezoid", None) or np.trapz   # renamed in numpy 2
_LOG_EPS = np.log(1e-17)                              # truncation level for negligible lags


# =============================================================================
# Inputs
# =============================================================================

def periodic_perfect(m, r):
    """Boolean mask of length m with every r-th inspection (r, 2r, ...) perfect."""
    mask = np.zeros(int(m), dtype=bool)
    if r >= 1:
        mask[int(r) - 1::int(r)] = True
    return mask


def _prepare(Y, t, perfect, r):
    Y = np.asarray(Y)
    if not np.all(np.equal(np.mod(Y, 1), 0)) or np.any(Y < 0):
        raise ValueError("Y must hold non-negative integer counts")
    Y = Y.astype(np.int64)
    t = np.asarray(t, dtype=float)
    if t.shape != Y.shape or np.any(t <= 0):
        raise ValueError("t must match Y in length and be strictly positive")
    if perfect is None:
        if r is None:
            raise ValueError("give either `perfect` (boolean mask) or `r` (period)")
        perfect = periodic_perfect(len(Y), r)
    perfect = np.asarray(perfect, dtype=bool)
    if perfect.shape != Y.shape:
        raise ValueError("perfect must match Y in length")
    return Y, t, perfect


def _block_positions(perfect):
    """Position of each inspection within its block (0 = first after a reset)."""
    n = len(perfect)
    idx = np.arange(n)
    p_idx = np.flatnonzero(perfect)
    if len(p_idx) == 0:                                      # no reset at all (BDA-U)
        return idx
    before = np.searchsorted(p_idx, idx, side="left")        # perfect inspections strictly before j
    start = np.where(before > 0, p_idx[np.maximum(before, 1) - 1] + 1, 0)
    return idx - start


class _Design:
    """Everything the sampler needs that does not change between iterations."""

    def __init__(self, Y, t, perfect, track_length, include_tail, q_update):
        if q_update not in ("full", "paper"):
            raise ValueError("q_update must be 'full' or 'paper'")
        p_idx = np.flatnonzero(perfect)
        last = int(p_idx[-1]) if len(p_idx) else -1
        n = len(Y) if (include_tail and q_update == "full") else last + 1
        Y, t, perfect = Y[:n], t[:n], perfect[:n]

        self.n_used = n
        self.n_blocks = len(p_idx)
        self.n_tail = n - (last + 1)
        self.sum_Y = int(Y.sum())
        self.exposure = float(track_length) * float(t.sum())
        self.L = float(track_length)

        pos = _block_positions(perfect) if n else np.zeros(0, dtype=int)
        Lmax = int(pos.max()) + 1 if n else 1
        self.lags = np.arange(Lmax)

        # W[j, lag] = t[j - lag] where the lag stays inside the block, else 0
        j = np.arange(n)[:, None]
        valid = self.lags[None, :] <= pos[:, None]
        W = np.where(valid, t[np.clip(j - self.lags[None, :], 0, None)], 0.0)

        # Successes and miss weights for the q update
        if q_update == "full":
            self.finds = int(Y[~perfect].sum())
            keep = np.ones(n, dtype=bool)
        else:                                                # Eq. 19 as published
            prev_ok = p_idx[pos[p_idx] >= 1] - 1             # inspection just before each perfect one
            self.finds = int(Y[prev_ok].sum())
            keep = perfect.copy()                            # only X_{cr-1} is needed

        # Fast path for equal intervals: the lag of a defect found at position p
        # is a geometric variable truncated at p, the same for every block, so
        # counts are pooled by position.
        self.regular = bool(q_update == "full" and n > 0 and np.all(t == t[0]))
        self.W = self.Yg = self.miss_w = None
        if self.regular:
            self.Ypos = np.bincount(pos, weights=Y, minlength=Lmax).astype(np.int64)
            self.Ysuffix = np.concatenate([np.cumsum(self.Ypos[::-1])[::-1], [0]])
            self.tri = np.tril(np.ones((Lmax, Lmax)))
            keep[:] = False

        # General case: pool inspections that share the same lag weights. Their
        # allocations are identically distributed, so they can be drawn together.
        keep &= Y > 0
        if keep.any():
            key = np.column_stack([W[keep], perfect[keep]])
            uniq, inv = np.unique(key, axis=0, return_inverse=True)
            self.W = uniq[:, :Lmax]
            self.Yg = np.bincount(np.ravel(inv), weights=Y[keep], minlength=len(uniq)).astype(np.int64)
            if q_update == "full":
                self.miss_w = np.broadcast_to(self.lags, self.W.shape)
            else:
                self.miss_w = np.broadcast_to((self.lags >= 1).astype(np.int64), self.W.shape)

        # Open tail: defects that arrived after the last perfect inspection and
        # are still undetected at the end of the data
        if self.n_tail > 0:
            k = np.arange(last + 1, n)
            self.tail_t = t[k]
            self.tail_exp = n - k                            # inspections each survivor escaped
        else:
            self.tail_t = None


# =============================================================================
# Gibbs sampler
# =============================================================================

def _run_chain(d, alpha, beta, v1, v2, num_iterations, rng):
    lam = rng.gamma(alpha + d.sum_Y, 1.0 / (beta + d.exposure))
    q = rng.uniform(0.05, 0.95)                              # over-dispersed start for R-hat

    Lmax = len(d.lags)
    out = np.empty((6, num_iterations))                      # lam, q, a, b, w1, w2
    for it in range(num_iterations):
        misses = 0
        if d.regular:
            # Lags beyond `cut` have relative weight below _EPS, so positions
            # p >= cut are untruncated geometrics and their sum is one
            # negative-binomial draw.
            cut = Lmax if q <= 0.0 else (1 if q >= 1.0 else min(Lmax, int(_LOG_EPS / np.log1p(-q)) + 1))
            pw = (1.0 - q) ** d.lags[:cut]
            P = d.tri[:cut, :cut] * pw
            P /= np.cumsum(pw)[:, None]
            M = rng.multinomial(d.Ypos[:cut], P)
            misses = int((M * d.lags[:cut]).sum())
            if d.Ysuffix[cut]:
                misses += int(rng.negative_binomial(d.Ysuffix[cut], q))
        elif d.W is not None:
            P = d.W * (1.0 - q) ** d.lags
            P /= P.sum(axis=1, keepdims=True)
            M = rng.multinomial(d.Yg, P)                     # arrival lag of every detected defect
            misses = int((M * d.miss_w).sum())

        survivors = 0
        if d.tail_t is not None:
            S = rng.poisson(lam * d.L * d.tail_t * (1.0 - q) ** d.tail_exp)
            survivors = int(S.sum())
            misses += int((S * d.tail_exp).sum())

        a, b = alpha + d.sum_Y + survivors, beta + d.exposure
        w1, w2 = v1 + d.finds, v2 + misses
        lam = rng.gamma(a, 1.0 / b)
        q = rng.beta(w1, w2)
        out[:, it] = lam, q, a, b, w1, w2
    return out


def fit_bdap(Y, t, perfect=None, r=None, alpha=1.0, beta=1.0, v1=1.0, v2=1.0,
             track_length=1.0, num_chains=2, num_iterations=10_000, burn_in=0.4,
             include_tail=True, q_update="full", method="exact", seed=None):
    """
    Fit the BDA-P model.

    method        "exact": independent draws from the exact posterior;
                  "gibbs": the data-augmentation Gibbs sampler.
                  Both return num_chains * (1 - burn_in) * num_iterations draws.

    Y, t          observed defects and interval length (days) per inspection
    perfect / r   boolean mask of perfect inspections, or the period r
    alpha, beta   Gamma prior on lambda (shape, rate), per day per km
    v1, v2        Beta prior on q
    track_length  L in km
    burn_in       fraction of each chain discarded at the start
    include_tail  use inspections after the last perfect one
    q_update      "full" (complete-data conditional) or "paper" (Eq. 19)
    seed          int or numpy SeedSequence; chains get independent streams

    Returns a dict with posterior means, 95% credible intervals, posterior
    hyper-parameters (alpha, beta, v1, v2), Gelman-Rubin statistics and the
    draws. For the Gibbs sampler the hyper-parameters are averages over
    iterations; for the exact method v1, v2 are the Beta distribution with the
    same mean and variance as the posterior of q.
    """
    if method not in ("exact", "gibbs"):
        raise ValueError("method must be 'exact' or 'gibbs'")
    if method == "exact" and q_update != "full":
        raise ValueError("q_update='paper' is only defined for method='gibbs'")
    Y, t, perfect = _prepare(Y, t, perfect, r)
    d = _Design(Y, t, perfect, track_length, include_tail, q_update)

    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    keep = num_iterations - int(round(num_iterations * burn_in))
    if method == "gibbs":
        draws = np.stack([
            _run_chain(d, alpha, beta, v1, v2, num_iterations, np.random.default_rng(s))[:, -keep:]
            for s in ss.spawn(num_chains)
        ])                                                   # (chains, 6, keep)
    else:
        n = d.n_used
        g = _exact_grid(Y[:n], t[:n], perfect[:n], alpha, beta, v1, v2, track_length)
        rng = np.random.default_rng(ss)
        q_draw = np.interp(rng.random((num_chains, keep)), g["cdf"], g["grid"])
        rate = np.interp(q_draw, g["grid"], g["rate"])
        lam_draw = rng.gamma(g["A"], 1.0 / rate)
        mean, var = q_draw.mean(), q_draw.var()
        nu = mean * (1 - mean) / var - 1 if var > 0 else np.nan
        draws = np.stack([lam_draw, q_draw, np.full_like(rate, g["A"]), rate,
                          np.full_like(rate, mean * nu), np.full_like(rate, (1 - mean) * nu)], axis=1)

    lam, q = draws[:, 0], draws[:, 1]
    return {
        "lambda_mean": float(lam.mean()),
        "lambda_ci_lower": float(np.percentile(lam, 2.5)),
        "lambda_ci_upper": float(np.percentile(lam, 97.5)),
        "q_mean": float(q.mean()),
        "q_ci_lower": float(np.percentile(q, 2.5)),
        "q_ci_upper": float(np.percentile(q, 97.5)),
        "alpha": float(draws[:, 2].mean()),
        "beta": float(draws[:, 3].mean()),
        "v1": float(draws[:, 4].mean()),
        "v2": float(draws[:, 5].mean()),
        "gr_lambda": gelman_rubin(lam) if num_chains > 1 else float("nan"),
        "gr_q": gelman_rubin(q) if num_chains > 1 else float("nan"),
        "method": method,
        "n_used": d.n_used,
        "n_blocks": d.n_blocks,
        "n_tail": d.n_tail,
        "chains_lambda": lam,
        "chains_q": q,
    }


# =============================================================================
# Exact posterior (latent variables integrated out)
# =============================================================================

def _marginal_terms(Y, t, perfect, qs):
    """
    Marginally, Y_j ~ Poisson(lambda * L * mu_j(q)), independent, with
        a_j = t_j + (1 - q) * a_{j-1}   (a resets after a perfect inspection)
        mu_j = a_j if inspection j is perfect, else q * a_j.
    Returns sum_j Y_j log mu_j and sum_j mu_j on the grid `qs`.
    """
    s1 = np.zeros_like(qs)
    expo = np.zeros_like(qs)
    a = np.zeros_like(qs)
    for y, tj, perf in zip(Y, t, perfect):
        a = tj + (1.0 - qs) * a
        mu = a if perf else qs * a
        if y:
            s1 += y * np.log(mu)
        expo += mu
        if perf:
            a = np.zeros_like(qs)
    return s1, expo


def _exact_grid(Y, t, perfect, alpha, beta, v1, v2, track_length, grid_size=2001):
    """Posterior density of q on a grid that zooms in on the region holding the mass."""
    A = alpha + Y.sum()

    def log_post(qs):
        s1, expo = _marginal_terms(Y, t, perfect, qs)
        rate = beta + track_length * expo
        return (v1 - 1) * np.log(qs) + (v2 - 1) * np.log1p(-qs) + s1 - A * np.log(rate), rate

    coarse = np.linspace(1e-6, 1.0 - 1e-6, 1025)
    lp, _ = log_post(coarse)
    inside = np.flatnonzero(lp >= lp.max() - 35.0)           # the rest holds < e^-35 of the mass
    lo = coarse[max(inside[0] - 1, 0)]
    hi = coarse[min(inside[-1] + 1, len(coarse) - 1)]

    qs = np.linspace(lo, hi, grid_size)
    lp, rate = log_post(qs)
    dens = np.exp(lp - lp.max())
    dens /= _trapz(dens, qs)
    cdf = np.concatenate([[0.0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(qs))])
    return {"grid": qs, "density": dens, "cdf": cdf / cdf[-1], "rate": rate, "A": A}


def exact_posterior(Y, t, perfect=None, r=None, alpha=1.0, beta=1.0, v1=1.0, v2=1.0,
                    track_length=1.0, include_tail=True, grid_size=2001):
    """
    Exact posterior of q (on a grid) and posterior mean of lambda.

    With lambda ~ Gamma(alpha, beta), lambda integrates out in closed form:
        p(q | Y) ∝ Beta(q; v1, v2) * prod_j mu_j(q)^{Y_j}
                   / (beta + L * sum_j mu_j(q))^{alpha + sum Y}
        lambda | q, Y ~ Gamma(alpha + sum Y, beta + L * sum_j mu_j(q)).
    When the data end on a perfect inspection, sum_j mu_j = sum t, so
    lambda | Y ~ Gamma(alpha + sum Y, beta + L * sum t) exactly.
    """
    Y, t, perfect = _prepare(Y, t, perfect, r)
    if not include_tail:
        p_idx = np.flatnonzero(perfect)
        n = int(p_idx[-1]) + 1 if len(p_idx) else 0
        Y, t, perfect = Y[:n], t[:n], perfect[:n]

    g = _exact_grid(Y, t, perfect, alpha, beta, v1, v2, track_length, grid_size)
    qs, dens, cdf = g["grid"], g["density"], g["cdf"]
    q_mean = float(_trapz(qs * dens, qs))
    return {
        "grid": qs,
        "density": dens,
        "q_mean": q_mean,
        "q_sd": float(np.sqrt(_trapz((qs - q_mean) ** 2 * dens, qs))),
        "q_ci_lower": float(np.interp(0.025, cdf, qs)),
        "q_ci_upper": float(np.interp(0.975, cdf, qs)),
        "lambda_mean": float(_trapz(dens * g["A"] / g["rate"], qs)),
    }


def q_mle(Y, t, perfect=None, r=None, grid_size=999):
    """Maximum-likelihood estimate of q (lambda profiled out), on a grid."""
    Y, t, perfect = _prepare(Y, t, perfect, r)
    if Y.sum() == 0:
        return 0.5
    qs = np.linspace(0.001, 0.999, grid_size)
    s1, expo = _marginal_terms(Y, t, perfect, qs)
    return float(qs[np.argmax(s1 - Y.sum() * np.log(expo))])
