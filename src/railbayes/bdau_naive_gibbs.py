"""
The standard Gibbs sampler for BDA-U that fails.

Kept to document the failure (paper, Section 3.3). Do not use it for inference;
use bdau.fit_bdau.

Each iteration, given lambda and q:
    1. for every inspection i, draw the arrivals N_i ~ Poisson(lambda * L * t_i)
       and raise the draw to Y_i - X_{i-1} when it is too small to explain
       the Y_i defects found; set X_i = X_{i-1} + N_i - Y_i;
    2. q      ~ Beta (v1 + sum(Y), v2 + sum(X));
    3. lambda ~ Gamma(alpha + sum(N), beta + L * sum(t)).

Steps 2 and 3 are the correct conditional distributions. Step 1 is not: the
arrivals are drawn from their prior, with only the lower bound enforced, and
not from their distribution given the observed counts and q. Whenever the
current lambda exceeds the rate actually observed, the surplus arrivals pile
up in X, sum(X) grows with every inspection, and q is pushed towards zero,
while nothing pulls lambda back down. The chain settles at a high lambda and
a q near zero, whatever the data say.
"""

import numpy as np

from .diagnostics import gelman_rubin


def _naive_chain(Y, t, alpha, beta, v1, v2, L, num_iterations, rng):
    exposure = L * t.sum()
    sum_Y = Y.sum()
    lam = rng.gamma(alpha, 1.0 / beta)
    q = rng.beta(v1, v2)
    trace = np.empty((2, num_iterations))
    for it in range(num_iterations):
        trace[:, it] = lam, q
        # Step 1. X_i = max(0, X_{i-1} + P_i - Y_i) with P_i ~ Poisson: the same
        # recursion as the loop above, written with cumulative sums.
        P = rng.poisson(lam * L * t)
        S = np.cumsum(P - Y)
        X = S - np.minimum(0, np.minimum.accumulate(S))
        sum_N = X[-1] + sum_Y
        q = rng.beta(v1 + sum_Y, v2 + X.sum())               # Step 2
        lam = rng.gamma(alpha + sum_N, 1.0 / (beta + exposure))  # Step 3
    return trace


def fit_bdau_naive_gibbs(Y, t, alpha=1.0, beta=1.0, v1=1.0, v2=1.0, track_length=1.0,
                         num_chains=2, num_iterations=10_000, burn_in=0.4, seed=None):
    """
    Run the failing sampler. Returns the same summary keys as bdau.fit_bdau,
    plus the full traces (burn-in included) as trace_lambda and trace_q.
    """
    Y = np.asarray(Y, dtype=np.int64)
    t = np.asarray(t, dtype=float)
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    traces = np.stack([_naive_chain(Y, t, alpha, beta, v1, v2, float(track_length), num_iterations,
                                    np.random.default_rng(s)) for s in ss.spawn(num_chains)])
    keep = num_iterations - int(round(num_iterations * burn_in))
    lam, q = traces[:, 0, -keep:], traces[:, 1, -keep:]
    return {
        "lambda_mean": float(lam.mean()),
        "lambda_ci_lower": float(np.percentile(lam, 2.5)),
        "lambda_ci_upper": float(np.percentile(lam, 97.5)),
        "q_mean": float(q.mean()),
        "q_ci_lower": float(np.percentile(q, 2.5)),
        "q_ci_upper": float(np.percentile(q, 97.5)),
        "gr_lambda": gelman_rubin(lam) if num_chains > 1 else float("nan"),
        "gr_q": gelman_rubin(q) if num_chains > 1 else float("nan"),
        "method": "naive_gibbs",
        "chains_lambda": lam, "chains_q": q,
        "trace_lambda": traces[:, 0], "trace_q": traces[:, 1],
    }
