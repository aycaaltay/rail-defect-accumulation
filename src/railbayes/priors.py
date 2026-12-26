"""The three prior settings used in the simulation studies."""

from .bdap import q_mle

PRIOR_TYPES = ["weak", "baseline", "strong"]
KAPPA = 100                        # prior effective sample size for lambda (strong prior)
TAU = 50                           # prior effective sample size for q (strong prior)


def prior_params(prior_type, Y, t, perfect, track_length, q_true=None, strong_q="mle", prob_mle=None):
    """
    Returns (alpha, beta, v1, v2) for lambda ~ Gamma(alpha, beta), q ~ Beta(v1, v2).
    For ZIA the second pair is (u1, u2) for p; pass `prob_mle`, a function
    returning the maximum-likelihood estimate of p, and read q as p below.

    weak      lambda ~ Gamma(1e-4, 1e-4),              q ~ Beta(1, 1)
    baseline  lambda ~ Gamma(1, 1),                    q ~ Beta(1, 1)
    strong    lambda ~ Gamma(KAPPA*lam_hat, KAPPA),    q ~ Beta(TAU*q_hat, TAU*(1-q_hat))

    lam_hat is the empirical rate sum(Y) / (L * sum(t)).
    q_hat depends on `strong_q`:
        "mle"      maximum-likelihood estimate from the same data (default)
        "uniform"  no q_hat: q keeps Beta(1, 1) under the strong prior too
        "true"     the simulation's true q (an oracle prior; not available in practice)
    `perfect` is the boolean mask of perfect inspections (all False for BDA-U).
    """
    if prior_type == "weak":
        return 1e-4, 1e-4, 1.0, 1.0
    if prior_type == "baseline":
        return 1.0, 1.0, 1.0, 1.0
    if prior_type == "strong":
        lam_hat = Y.sum() / (track_length * t.sum())
        alpha, beta = max(KAPPA * lam_hat, 1e-4), float(KAPPA)
        if strong_q == "uniform":
            return alpha, beta, 1.0, 1.0
        if strong_q == "true":
            q_hat = q_true
        else:
            q_hat = prob_mle() if prob_mle is not None else q_mle(Y, t, perfect)
        q_hat = min(max(q_hat, 0.01), 0.99)
        return alpha, beta, TAU * q_hat, TAU * (1.0 - q_hat)
    raise ValueError(f"unknown prior type: {prior_type}")
