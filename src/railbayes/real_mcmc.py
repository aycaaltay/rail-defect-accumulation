"""
Real-data fits with the paper's samplers.

    poisson   random-walk Metropolis-Hastings on log(lambda) (railbayes.poisson)
    zia       Gibbs sampler of Algorithm 1 (railbayes.zia)
    bdap      Gibbs sampler of Algorithm 2 (railbayes.bdap); ultrasound inspections are perfect

One call fits one model under one prior to one case (Track 1 Season 1,
Track 1 Season 2 or Track 2) and writes, to results/real/<case>/:

    <model>_<prior>_results.csv   posterior summary, convergence, log-likelihood,
                                  log marginal likelihood, MLE (one row)
    <model>_<prior>_chains.npz    every draw, burn-in included
    <model>_<prior>_trace.png     trace plots and posterior densities
    summary.csv                   the results of every model and prior run so far for the case

The log marginal likelihood is computed by numerical integration
(railbayes.compare.log_evidence), not from the draws.
"""

import time
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import bdap, poisson, zia  # noqa: E402
from .compare import log_evidence, loglik_bdap, loglik_poisson, loglik_zia  # noqa: E402
from .diagnostics import effective_sample_size, gelman_rubin  # noqa: E402
from .priors import PRIOR_TYPES, prior_params  # noqa: E402
from .realdata import REAL_DIR, REPO, load_case  # noqa: E402

MODELS = ["poisson", "zia", "bdap"]
LABELS = {"poisson": ("Poisson", None), "zia": ("ZIA", "p"), "bdap": ("BDA-P", "q")}
METHODS = {"poisson": "Metropolis-Hastings", "zia": "Gibbs (Algorithm 1)", "bdap": "Gibbs (Algorithm 2)"}
RESULTS_ROOT = REPO / "results" / "real"
CHAIN_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]


# =============================================================================
# Sampling
# =============================================================================

def run_chains(model, Y, t, perfect, length, prior, iterations, burn_in, chains, seed):
    """
    Full chains, burn-in included: (lambda draws, p or q draws or None, extra info),
    each of shape (chains, iterations).
    """
    streams = seed.spawn(chains)
    if model == "poisson":
        rate = (Y.sum() + 0.5) / (length * t.sum())
        starts = [1.0] if chains == 1 else np.geomspace(0.2, 5.0, chains)   # over-dispersed starts for R-hat
        runs = [poisson.mh_chain(Y, t, prior[0], prior[1], length, iterations, np.random.default_rng(s),
                                 start=rate * f, burn_in=burn_in) for s, f in zip(streams, starts)]
        return np.stack([r[0] for r in runs]), None, {"mh_acceptance": [round(r[1], 3) for r in runs]}
    a, b, v1, v2 = prior
    if model == "zia":
        d = zia._Design(Y, t, length, perfect)
        out = np.stack([zia._gibbs_chain(d, a, b, v1, v2, iterations, np.random.default_rng(s)) for s in streams])
    elif model == "bdap":
        Yp, tp, pp = bdap._prepare(Y, t, perfect, None)
        d = bdap._Design(Yp, tp, pp, length, True, "full")
        out = np.stack([bdap._run_chain(d, a, b, v1, v2, iterations, np.random.default_rng(s)) for s in streams])
    else:
        raise ValueError(f"unknown model for real data: {model}")
    return out[:, 0], out[:, 1], {}


# =============================================================================
# Figures
# =============================================================================

def density(x, grid):
    """Gaussian kernel density estimate (Silverman's bandwidth)."""
    x = x[:: max(1, len(x) // 20_000)]
    h = 1.06 * x.std() * len(x) ** -0.2
    if not h > 0:
        return np.zeros_like(grid)
    z = (grid[:, None] - x[None, :]) / h
    return np.exp(-0.5 * z * z).sum(axis=1) / (len(x) * h * np.sqrt(2 * np.pi))


def trace_plot(title, model, lam, x, cut, path):
    """Trace plots (left) and posterior densities (right) of lambda and p or q."""
    name, sym = LABELS[model]
    rows = [(lam, r"\lambda", 0.0, None)] + ([(x, sym, 0.0, 1.0)] if x is not None else [])
    fig, axes = plt.subplots(len(rows), 2, figsize=(14, 4.25 * len(rows)), squeeze=False)
    for row, (draws, label, lo, hi) in enumerate(rows):
        ax = axes[row, 0]
        for c in range(draws.shape[0]):
            ax.plot(draws[c], color=CHAIN_COLORS[c % len(CHAIN_COLORS)], linewidth=0.6, label=f"Chain {c + 1}")
        ax.axvline(cut, color="red", linestyle="--", linewidth=1)
        ax.set_title(f"Trace plot for ${label}$ for the {name} model")
        ax.set_xlabel("Iteration")
        ax.legend(loc="upper right")
        kept = draws[:, cut:].ravel()
        top = hi if hi is not None else float(np.percentile(kept, 99.9)) * 1.3
        grid = np.linspace(lo, top, 500)
        ax = axes[row, 1]
        ax.plot(grid, density(kept, grid), color="black", linewidth=1.5)
        ax.set_xlim(lo, top)
        ax.set_ylim(bottom=0)
        ax.set_title(f"Probability density function of ${label}$ for the {name} model")
        ax.set_xlabel(f"${label}$")
        ax.set_ylabel("Density")
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# One case, one model, one prior
# =============================================================================

def fit_data(Y, t, perfect, length, model, prior="baseline", iterations=10_000, burn_in=0.6, chains=3,
             seed=None):
    """
    Fits one model under one prior to (Y, t, perfect) with the paper's sampler.

    Returns (row, lambda draws, p or q draws or None, burn-in iterations, extra
    sampler information); the draws are full chains, burn-in included.
    `seed` is an int or a numpy SeedSequence.
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS} for real data")
    if prior not in PRIOR_TYPES:
        raise ValueError(f"prior must be one of {PRIOR_TYPES}")
    cut = int(round(iterations * burn_in))
    if not 0 <= cut < iterations:
        raise ValueError("burn-in must leave at least one draw")
    Y, t, perfect = np.asarray(Y), np.asarray(t, dtype=float), np.asarray(perfect, dtype=bool)

    # prior; the strong prior is centred on the MLE
    prob_mle = None
    if model == "zia":
        prob_mle = zia.p_mle(Y, t, length, perfect=perfect)
    elif model == "bdap":
        prob_mle = bdap.q_mle(Y, t, perfect)
    a0, b0, v10, v20 = prior_params(prior, Y, t, perfect, length,
                                    prob_mle=(lambda: prob_mle) if prob_mle is not None else (lambda: 0.5))

    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    lam_full, x_full, extra = run_chains(model, Y, t, perfect, length, (a0, b0, v10, v20),
                                         iterations, burn_in, chains, ss)
    lam = lam_full[:, cut:]
    rate = b0 + length * t.sum()                             # prior rate + exposure
    row = {
        "model": model, "prior_type": prior, "method": METHODS[model],
        "iterations": iterations, "burn_in": burn_in, "chains": chains,
        "n_inspections": len(Y), "n_perfect": int(perfect.sum()), "defects": int(Y.sum()),
        "days": float(t.sum()), "length_km": length, "prior_alpha": a0, "prior_beta": b0,
        "lambda_mean": lam.mean(), "lambda_sd": lam.std(),
        "lambda_ci_lower": np.percentile(lam, 2.5), "lambda_ci_upper": np.percentile(lam, 97.5),
        "lambda_shape": lam.mean() * rate, "lambda_rate": rate,
        "gr_lambda": gelman_rubin(lam) if chains > 1 else np.nan, "ess_lambda": round(effective_sample_size(lam), 1),
        "lambda_hat": Y.sum() / (length * t.sum()),
    }
    if x_full is not None:
        x = x_full[:, cut:]
        m, v = x.mean(), x.var()
        nu = m * (1 - m) / v - 1 if v > 0 else np.nan            # Beta with the same mean and variance
        row |= {
            "prob": LABELS[model][1], "prior_prob_1": v10, "prior_prob_2": v20,
            "prob_mean": m, "prob_sd": np.sqrt(v),
            "prob_ci_lower": np.percentile(x, 2.5), "prob_ci_upper": np.percentile(x, 97.5),
            "prob_beta_1": m * nu, "prob_beta_2": (1 - m) * nu,
            "gr_prob": gelman_rubin(x) if chains > 1 else np.nan, "ess_prob": round(effective_sample_size(x), 1),
            "prob_mle": prob_mle,
        }
    lam_flat = lam.ravel()
    if model == "poisson":
        ll = loglik_poisson(Y, t, lam_flat, length)
    elif model == "zia":
        ll = loglik_zia(Y, t, perfect, lam_flat, x.ravel(), length)
    else:
        ll = loglik_bdap(Y, t, perfect, lam_flat, x.ravel(), length)
    row["mean_loglik"] = float(np.mean(ll))
    row["log_evidence"] = log_evidence(model, Y, t, perfect, a0, b0, v10, v20, length)
    if extra:
        row |= {k: str(v) for k, v in extra.items()}
    return row, lam_full, x_full, cut, extra


def fit_case(track, season, model, prior="baseline", iterations=10_000, burn_in=0.6, chains=3,
             seed=20261213, results_root=RESULTS_ROOT, data_dir=REAL_DIR):
    """Fits one case, writes the files listed in the module docstring and returns the result row."""
    start = time.perf_counter()
    case = load_case(track, season, data_dir)
    label, Y, t, perfect, length = case["label"], case["Y"], case["t"], case["perfect"], case["length"]
    out = Path(results_root) / label
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{model}_{prior}"
    print(f"{label}: rows {case['rows'][0]}-{case['rows'][1]} of Track{track}.csv, {len(Y)} inspections "
          f"({int(perfect.sum())} perfect), {int(Y.sum())} defects, {t.sum():g} days, {length} km")
    print(f"Model {LABELS[model][0]} ({METHODS[model]}), {prior} prior, {chains} chains x {iterations} iterations, "
          f"first {int(round(iterations * burn_in))} discarded, seed {seed}", flush=True)

    ss = np.random.SeedSequence([seed, zlib.crc32(label.encode()), zlib.crc32(model.encode()),
                                 zlib.crc32(prior.encode())])
    fitted, lam_full, x_full, cut, extra = fit_data(Y, t, perfect, length, model, prior, iterations, burn_in,
                                                    chains, ss)
    row = {"case": label, "rows_from": case["rows"][0], "rows_to": case["rows"][1], "seed": seed, **fitted}
    row["seconds"] = round(time.perf_counter() - start, 1)

    pd.DataFrame([row]).to_csv(out / f"{stem}_results.csv", index=False)
    np.savez_compressed(out / f"{stem}_chains.npz", lambda_draws=lam_full,
                        prob_draws=x_full if x_full is not None else np.empty((0, 0)), burn_in_iterations=cut)
    trace_plot(f"{label.replace('Season', ', Season ').replace('Track', 'Track ')}: {prior} prior",
               model, lam_full, x_full, cut, out / f"{stem}_trace.png")
    summary = update_summary(out)

    print(f"E[lambda] = {row['lambda_mean']:.5f} per day per km, 95% CI {row['lambda_ci_lower']:.5f}-"
          f"{row['lambda_ci_upper']:.5f}, R-hat {row['gr_lambda']:.4f}")
    if x_full is not None:
        print(f"E[{row['prob']}] = {row['prob_mean']:.3f}, 95% CI {row['prob_ci_lower']:.3f}-{row['prob_ci_upper']:.3f}, "
              f"R-hat {row['gr_prob']:.4f}; MLE {row['prob_mle']:.3f}")
    print(f"Mean log-likelihood {row['mean_loglik']:.3f}, log marginal likelihood {row['log_evidence']:.3f}"
          + (" (strong prior: centred on the same data, so not a fair comparison)" if prior == "strong" else ""))
    if "mh_acceptance" in extra:
        print(f"MH acceptance after burn-in: {extra['mh_acceptance']}")
    print(f"Wrote {stem}_results.csv, {stem}_chains.npz, {stem}_trace.png and {summary.name} to {out} "
          f"({row['seconds']} s)", flush=True)
    return row


def update_summary(folder):
    """Collects every <model>_<prior>_results.csv of a case into summary.csv."""
    folder = Path(folder)
    parts = [pd.read_csv(p) for p in sorted(folder.glob("*_results.csv"))]
    df = pd.concat(parts, ignore_index=True)
    df["_m"] = df["model"].map({m: i for i, m in enumerate(MODELS)})
    df["_p"] = df["prior_type"].map({p: i for i, p in enumerate(PRIOR_TYPES)})
    df = df.sort_values(["_p", "_m"]).drop(columns=["_m", "_p"])
    path = folder / "summary.csv"
    df.to_csv(path, index=False)
    return path
