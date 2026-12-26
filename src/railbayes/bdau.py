"""
BDA-U: Binomial Defect Accumulation, Unbounded (no perfect inspections).

Model (paper, Sections 2.3 and 3.3)
-----------------------------------
Defects arrive as a Poisson process with rate lambda per day per km on a track
of length L. Every inspection finds each defect present with probability q;
missed defects stay on the track indefinitely.

By Poisson thinning the latent counts integrate out exactly (Proposition,
Eq. 24): the observations are independent with

    Y_i ~ Poisson(lambda * L * g_i(q)),
    g_i(q) = q * sum_{k <= i} t_k (1 - q)^(i - k)      (= t [1 - (1 - q)^i] for equal intervals).

Priors: lambda ~ Gamma(alpha, beta) (shape, rate), q ~ Beta(v1, v2).

Fitting methods
---------------
"nuts"   No-U-Turn Sampler (Hoffman & Gelman, 2014; paper Algorithm 3) on
         theta = log(lambda), phi = logit(q), using the exact marginal
         log-likelihood (Eq. 26) and its gradient. Step size is tuned by dual
         averaging and the mass matrix is estimated during warm-up.
         With numba installed the sampler runs compiled (_nuts_compiled.py),
         many times faster; otherwise the NumPy version in this file is used.
         The two use different random streams, so their draws differ.
"exact"  lambda also integrates out, leaving a one-dimensional posterior for
         q; draws are independent (no warm-up, no convergence question).
         BDA-U is BDA-P with no perfect inspection, so this reuses bdap.py.
"gibbs"  data-augmentation Gibbs sampler with exact conditionals (bdap.py).
         Valid, but mixes slowly here: check R-hat and the effective sample size.

The standard Gibbs sampler that fails on this model is in bdau_naive_gibbs.py.
"""

import numpy as np

from .bdap import exact_posterior as _exact_posterior_bdap
from .bdap import fit_bdap
from .diagnostics import effective_sample_size, gelman_rubin

try:                                                         # compiled NUTS, used when numba is installed
    from . import _nuts_compiled
    HAVE_NUMBA = True
except ImportError:
    _nuts_compiled = None
    HAVE_NUMBA = False

__all__ = ["LogPosterior", "fit_bdau", "exact_posterior"]

_MAX_ENERGY_ERROR = 1000.0                                   # divergence threshold


def _check_inputs(Y, t):
    Y = np.asarray(Y)
    if np.any(Y < 0) or not np.all(np.equal(np.mod(Y, 1), 0)):
        raise ValueError("Y must hold non-negative integer counts")
    t = np.asarray(t, dtype=float)
    if t.shape != Y.shape or np.any(t <= 0):
        raise ValueError("t must match Y in length and be strictly positive")
    return Y.astype(np.int64), t


# =============================================================================
# Log posterior and gradient in the unconstrained parameters
# =============================================================================

class LogPosterior:
    """
    log pi(theta, phi | Y) of Eq. 29, up to a constant, and its gradient.

    theta = log(lambda), phi = log(q / (1 - q)). Calling the object with
    x = (theta, phi) returns (log density, gradient).
    """

    def __init__(self, Y, t, alpha=1.0, beta=1.0, v1=1.0, v2=1.0, track_length=1.0):
        self.Y, self.t = _check_inputs(Y, t)
        self.alpha, self.beta, self.v1, self.v2 = alpha, beta, v1, v2
        self.L = float(track_length)
        self.sum_Y = float(self.Y.sum())
        self.found = self.Y > 0
        self.Y_found = self.Y[self.found].astype(float)
        m = len(self.Y)
        self.index = np.arange(1.0, m + 1.0)                 # inspection number i
        self.lags = np.arange(m, dtype=float)
        self.equal = bool(np.all(self.t == self.t[0]))

    def _g(self, q, log_1mq):
        """g_i(q) and its derivative with respect to q."""
        if self.equal:
            il = self.index * log_1mq
            g = -self.t[0] * np.expm1(il)                    # t [1 - (1-q)^i]
            dg = self.t[0] * self.index * np.exp(il - log_1mq)
        else:
            m = len(self.t)
            a = np.convolve(self.t, np.exp(self.lags * log_1mq))[:m]
            da = -np.convolve(self.t, self.lags * np.exp((self.lags - 1.0) * log_1mq))[:m]
            g, dg = q * a, a + q * da
        return g, dg

    def __call__(self, x):
        theta, phi = float(x[0]), float(x[1])
        with np.errstate(all="ignore"):
            lam = np.exp(theta)
            log_q = -np.logaddexp(0.0, -phi)
            log_1mq = -np.logaddexp(0.0, phi)
            q = np.exp(log_q)
            g, dg = self._g(q, log_1mq)
            sum_g = g.sum()
            logp = (self.sum_Y * theta + self.Y_found @ np.log(g[self.found]) - lam * self.L * sum_g
                    + self.alpha * theta - self.beta * lam                  # Gamma prior + Jacobian
                    + self.v1 * log_q + self.v2 * log_1mq)                  # Beta prior + Jacobian
            d_theta = self.sum_Y - lam * self.L * sum_g + self.alpha - self.beta * lam
            d_q = self.Y_found @ (dg[self.found] / g[self.found]) - lam * self.L * dg.sum()
            d_phi = d_q * q * (1.0 - q) + self.v1 * (1.0 - q) - self.v2 * q
        grad = np.array([d_theta, d_phi])
        if not (np.isfinite(logp) and np.all(np.isfinite(grad))):
            return -np.inf, np.zeros(2)
        return float(logp), grad


# =============================================================================
# No-U-Turn Sampler (paper Algorithm 3)
# =============================================================================

class _Whitened:
    """The target in coordinates z with x = mean + chol @ z (mass-matrix adaptation)."""

    def __init__(self, target, mean, chol):
        self.target, self.mean, self.chol = target, mean, chol

    def to_x(self, z):
        return self.mean + self.chol @ z

    def to_z(self, x):
        return np.linalg.solve(self.chol, x - self.mean)

    def __call__(self, z):
        logp, grad = self.target(self.to_x(z))
        return logp, self.chol.T @ grad


def _leapfrog(f, z, r, grad, eps):
    """Eqs. 30-32: half step in momentum, full step in position, half step in momentum."""
    r = r + 0.5 * eps * grad
    z = z + eps * r
    logp, grad = f(z)
    r = r + 0.5 * eps * grad
    return z, r, grad, logp


def _build_tree(f, z, r, grad, log_u, direction, depth, eps, joint0, rng):
    """
    Recursive doubling. Returns the two ends of the subtree, one candidate
    drawn uniformly from its slice-valid states, the number of valid states,
    a continue flag, and acceptance statistics for step-size tuning.
    """
    if depth == 0:
        z1, r1, g1, lp1 = _leapfrog(f, z, r, grad, direction * eps)
        joint = lp1 - 0.5 * (r1 @ r1)                        # Eq. 28
        valid = int(log_u <= joint)                          # inside the slice (Eq. 33)
        keep_going = log_u < joint + _MAX_ENERGY_ERROR
        accept = min(1.0, np.exp(min(joint - joint0, 0.0))) if np.isfinite(joint) else 0.0
        return z1, r1, g1, z1, r1, g1, z1, g1, lp1, valid, keep_going, accept, 1, not keep_going

    zm, rm, gm, zp, rp, gp, zc, gc, lpc, n, ok, acc, n_acc, div = _build_tree(
        f, z, r, grad, log_u, direction, depth - 1, eps, joint0, rng)
    if ok:
        if direction == -1:
            zm, rm, gm, _, _, _, z2, g2, lp2, n2, ok2, acc2, n_acc2, div2 = _build_tree(
                f, zm, rm, gm, log_u, direction, depth - 1, eps, joint0, rng)
        else:
            _, _, _, zp, rp, gp, z2, g2, lp2, n2, ok2, acc2, n_acc2, div2 = _build_tree(
                f, zp, rp, gp, log_u, direction, depth - 1, eps, joint0, rng)
        if n + n2 > 0 and rng.random() < n2 / (n + n2):
            zc, gc, lpc = z2, g2, lp2
        span = zp - zm
        ok = ok2 and (span @ rm >= 0) and (span @ rp >= 0)   # no U-turn (Eq. 34)
        n, acc, n_acc, div = n + n2, acc + acc2, n_acc + n_acc2, div or div2
    return zm, rm, gm, zp, rp, gp, zc, gc, lpc, n, ok, acc, n_acc, div


def _nuts_step(f, z, logp, grad, eps, max_depth, rng):
    r0 = rng.standard_normal(len(z))
    joint0 = logp - 0.5 * (r0 @ r0)
    log_u = joint0 - rng.exponential()                       # slice variable (Eq. 33)
    zm = zp = z
    rm = rp = r0
    gm = gp = grad
    n, depth, ok, diverged = 1, 0, True, False
    acc = n_acc = 0
    while ok and depth < max_depth:
        direction = 1 if rng.random() < 0.5 else -1
        if direction == -1:
            zm, rm, gm, _, _, _, zc, gc, lpc, n2, ok2, a, na, div = _build_tree(
                f, zm, rm, gm, log_u, direction, depth, eps, joint0, rng)
        else:
            _, _, _, zp, rp, gp, zc, gc, lpc, n2, ok2, a, na, div = _build_tree(
                f, zp, rp, gp, log_u, direction, depth, eps, joint0, rng)
        if ok2 and rng.random() < min(1.0, n2 / n):
            z, grad, logp = zc, gc, lpc
        n += n2
        span = zp - zm
        ok = ok2 and (span @ rm >= 0) and (span @ rp >= 0)
        acc, n_acc, diverged = acc + a, n_acc + na, diverged or div
        depth += 1
    return z, logp, grad, acc / max(n_acc, 1), depth, diverged


def _reasonable_step_size(f, z, logp, grad, rng):
    """Heuristic of Hoffman & Gelman (Algorithm 4): acceptance of one step crosses 0.5."""
    eps = 1.0
    r = rng.standard_normal(len(z))
    joint0 = logp - 0.5 * (r @ r)

    def change(e):
        with np.errstate(all="ignore"):
            _, r1, _, lp1 = _leapfrog(f, z, r, grad, e)
            return lp1 - 0.5 * (r1 @ r1) - joint0

    delta = change(eps)
    for _ in range(60):                                      # back off from non-finite regions
        if np.isfinite(delta):
            break
        eps *= 0.5
        delta = change(eps)
    a = 1.0 if delta > np.log(0.5) else -1.0
    for _ in range(60):
        if not a * delta > -a * np.log(2.0):
            break
        eps *= 2.0 ** a
        delta = change(eps)
        if not np.isfinite(delta):
            delta = -np.inf
    return eps


class _DualAveraging:
    """Step-size adaptation (Hoffman & Gelman, Algorithm 6)."""

    def __init__(self, eps0, target_accept):
        self.mu = np.log(10.0 * eps0)
        self.target = target_accept
        self.h_bar, self.log_eps_bar, self.k = 0.0, np.log(eps0), 0
        self.eps = eps0

    def update(self, accept):
        self.k += 1
        w = 1.0 / (self.k + 10.0)
        self.h_bar = (1.0 - w) * self.h_bar + w * (self.target - accept)
        log_eps = self.mu - np.sqrt(self.k) / 0.05 * self.h_bar
        eta = self.k ** -0.75
        self.log_eps_bar = eta * log_eps + (1.0 - eta) * self.log_eps_bar
        self.eps = float(np.exp(log_eps))

    def final(self):
        return float(np.exp(self.log_eps_bar))


def _metric_from(draws):
    """Mean and Cholesky factor of a regularised covariance of warm-up draws."""
    n, dim = draws.shape
    cov = np.cov(draws, rowvar=False) * n / (n + 5.0) + 1e-3 * 5.0 / (n + 5.0) * np.eye(dim)
    try:
        return draws.mean(axis=0), np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        return draws.mean(axis=0), np.diag(np.sqrt(np.diag(cov)))


def _nuts_chain(target, x0, num_iterations, num_warmup, rng, target_accept, max_depth):
    """
    Warm-up in three windows (25% / 50% / 25%): the first two each end by
    re-estimating the mass matrix; the step size is re-tuned in every window
    and frozen at the end of the third.
    """
    dim = len(x0)
    f = _Whitened(target, np.zeros(dim), np.eye(dim))
    x = np.asarray(x0, dtype=float)
    z = f.to_z(x)
    logp, grad = f(z)
    if not np.isfinite(logp):
        raise ValueError("log posterior is not finite at the starting point")

    w1, w2 = int(0.25 * num_warmup), int(0.75 * num_warmup)
    adapt_metric = num_warmup >= 40
    out = np.empty((num_iterations, dim))
    depths = np.zeros(num_iterations, dtype=int)
    n_div = 0
    window_start = 0
    da = _DualAveraging(_reasonable_step_size(f, z, logp, grad, rng), target_accept) if num_warmup else None
    eps = da.eps if da else _reasonable_step_size(f, z, logp, grad, rng)

    for it in range(num_iterations):
        with np.errstate(over="ignore", invalid="ignore"):   # runaway trajectories are caught as divergences
            z, logp, grad, accept, depth, diverged = _nuts_step(f, z, logp, grad, eps, max_depth, rng)
        out[it] = f.to_x(z)
        depths[it] = depth
        if it < num_warmup:
            da.update(accept)
            eps = da.eps
            end_of_window = it + 1 in (w1, w2)
            if end_of_window and adapt_metric:
                start = window_start + (it + 1 - window_start) // 2 if it + 1 == w1 else window_start
                mean, chol = _metric_from(out[start:it + 1])
                x = out[it]
                f = _Whitened(target, mean, chol)
                z = f.to_z(x)
                logp, grad = f(z)
                da = _DualAveraging(_reasonable_step_size(f, z, logp, grad, rng), target_accept)
                eps = da.eps
                window_start = it + 1
            if it + 1 == num_warmup:
                eps = da.final()
        elif diverged:
            n_div += 1
    return out, {"step_size": eps, "mean_tree_depth": float(depths[num_warmup:].mean()) if num_iterations > num_warmup else np.nan,
                 "divergences": n_div}


# =============================================================================
# Public interface
# =============================================================================

def _moment_match_gamma(x):
    m, v = x.mean(), x.var()
    return (m * m / v, m / v) if v > 0 else (np.nan, np.nan)


def _moment_match_beta(x):
    m, v = x.mean(), x.var()
    nu = m * (1 - m) / v - 1 if v > 0 else np.nan
    return m * nu, (1 - m) * nu


def fit_bdau(Y, t, alpha=1.0, beta=1.0, v1=1.0, v2=1.0, track_length=1.0,
             method="nuts", num_chains=2, num_iterations=10_000, burn_in=0.4,
             target_accept=0.8, max_tree_depth=10, seed=None, compiled=None):
    """
    Fit the BDA-U model.

    Y, t          observed defects and interval length (days) per inspection
    alpha, beta   Gamma prior on lambda (shape, rate), per day per km
    v1, v2        Beta prior on q
    track_length  L in km
    method        "nuts", "exact" or "gibbs" (see the module docstring)
    burn_in       fraction of each chain used as warm-up and discarded
    seed          int or numpy SeedSequence; chains get independent streams
    compiled      NUTS only: True/False forces the compiled or the NumPy sampler;
                  None (default) uses the compiled one when numba is installed

    Returns posterior means, 95% credible intervals, Gelman-Rubin statistics,
    effective sample sizes and the retained draws. alpha, beta, v1, v2 in the
    result are the Gamma and Beta distributions that match the posterior mean
    and variance of lambda and q (for "exact" and "gibbs" see bdap.fit_bdap).
    """
    Y, t = _check_inputs(Y, t)
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)

    if method in ("exact", "gibbs"):
        res = fit_bdap(Y, t, perfect=np.zeros(len(Y), dtype=bool), alpha=alpha, beta=beta, v1=v1, v2=v2,
                       track_length=track_length, num_chains=num_chains, num_iterations=num_iterations,
                       burn_in=burn_in, include_tail=True, q_update="full", method=method, seed=ss)
        res.pop("n_blocks"), res.pop("n_tail"), res.pop("n_used")
    elif method == "nuts":
        target = LogPosterior(Y, t, alpha, beta, v1, v2, track_length)
        num_warmup = int(round(num_iterations * burn_in))
        rate_hat = max(float(Y.sum()), 0.5) / (track_length * t.sum())
        use_compiled = HAVE_NUMBA if compiled is None else bool(compiled)
        if use_compiled and not HAVE_NUMBA:
            raise RuntimeError("compiled=True needs numba (pip install numba)")
        Y_float = Y.astype(np.float64)
        lam_chains, q_chains, infos = [], [], []
        for s in ss.spawn(num_chains):
            rng = np.random.default_rng(s)
            x0 = np.array([np.log(rate_hat) + rng.normal(0.0, 0.5), rng.uniform(-2.0, 2.0)])  # over-dispersed
            if use_compiled:
                draws, eps, depth, n_div, status = _nuts_compiled.nuts_chain(
                    Y_float, t, float(Y.sum()), float(track_length), float(alpha), float(beta),
                    float(v1), float(v2), float(x0[0]), float(x0[1]), int(num_iterations), int(num_warmup),
                    float(target_accept), int(max_tree_depth), int(rng.integers(0, 2**32 - 1)))
                if status != 0:
                    raise ValueError("log posterior is not finite at the starting point")
                info = {"step_size": eps, "mean_tree_depth": depth, "divergences": n_div}
            else:
                draws, info = _nuts_chain(target, x0, num_iterations, num_warmup, rng, target_accept, max_tree_depth)
            draws = draws[num_warmup:]
            lam_chains.append(np.exp(draws[:, 0]))
            q_chains.append(1.0 / (1.0 + np.exp(-draws[:, 1])))
            infos.append(info)
        lam, q = np.array(lam_chains), np.array(q_chains)
        a_post, b_post = _moment_match_gamma(lam)
        v1_post, v2_post = _moment_match_beta(q)
        res = {
            "lambda_mean": float(lam.mean()),
            "lambda_ci_lower": float(np.percentile(lam, 2.5)),
            "lambda_ci_upper": float(np.percentile(lam, 97.5)),
            "q_mean": float(q.mean()),
            "q_ci_lower": float(np.percentile(q, 2.5)),
            "q_ci_upper": float(np.percentile(q, 97.5)),
            "alpha": float(a_post), "beta": float(b_post), "v1": float(v1_post), "v2": float(v2_post),
            "gr_lambda": gelman_rubin(lam) if num_chains > 1 else float("nan"),
            "gr_q": gelman_rubin(q) if num_chains > 1 else float("nan"),
            "method": "nuts",
            "nuts_backend": "numba" if use_compiled else "numpy",
            "chains_lambda": lam, "chains_q": q,
            "step_size": float(np.mean([i["step_size"] for i in infos])),
            "mean_tree_depth": float(np.mean([i["mean_tree_depth"] for i in infos])),
            "divergences": int(sum(i["divergences"] for i in infos)),
        }
    else:
        raise ValueError("method must be 'nuts', 'exact' or 'gibbs'")

    res["ess_lambda"] = effective_sample_size(res["chains_lambda"])
    res["ess_q"] = effective_sample_size(res["chains_q"])
    return res


def exact_posterior(Y, t, alpha=1.0, beta=1.0, v1=1.0, v2=1.0, track_length=1.0, grid_size=2001):
    """Exact posterior of q on a grid and posterior mean of lambda (see bdap.exact_posterior)."""
    Y, t = _check_inputs(Y, t)
    return _exact_posterior_bdap(Y, t, perfect=np.zeros(len(Y), dtype=bool), alpha=alpha, beta=beta,
                                 v1=v1, v2=v2, track_length=track_length, grid_size=grid_size)
