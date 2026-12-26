#!/usr/bin/env python3
"""
LEGACY (kept for comparison, not rerun). Original real-data trace plots (replaced by main.py -r). The paper's results come from
main.py; see the README. Defaults point at results/archive/ so that nothing new is overwritten.

Trace plots and posterior densities of the Gibbs samplers on the real tracks.

    python experiments/legacy/fig_real_traces.py

For each case (Track 1 Season 1, Track 1 Season 2, Track 2) and each of ZIA and
BDA-P, runs the paper's Gibbs sampler (3 chains, 10,000 iterations, the first
60% discarded) with the baseline priors and writes
results/real/figures/<case>_<model>_trace.png. For the Poisson baseline it
runs random-walk Metropolis-Hastings on log(lambda) (railbayes.poisson), with
the chains started at 0.2, 1 and 5 times the estimated rate. Also prints the posterior means,
Gelman-Rubin statistics and the exact posterior means for comparison.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_real import REPO, cases, read_track  # noqa: E402
from railbayes import bdap, poisson, zia  # noqa: E402
from railbayes.diagnostics import gelman_rubin  # noqa: E402

CHAINS, ITERATIONS, BURN_IN = 3, 10_000, 0.6
COLORS = ["tab:blue", "tab:orange", "tab:green"]
LABELS = {"poisson": ("Poisson", None), "zia": ("ZIA", "p"), "bdap": ("BDA-P", "q")}
FILE_NAMES = {"Track1 season 1": "Season1", "Track1 season 2": "Season2", "Track2": "Track2"}


def gibbs_chains(model, Y, t, perfect, length, seed):
    """Full chains, burn-in included: arrays (chains, iterations) for lambda and p or q."""
    streams = np.random.SeedSequence(seed).spawn(CHAINS)
    if model == "poisson":
        rate = (Y.sum() + 0.5) / (length * t.sum())
        runs = [poisson.mh_chain(Y, t, 1.0, 1.0, length, ITERATIONS, np.random.default_rng(s), start=rate * f,
                                 burn_in=BURN_IN) for s, f in zip(streams, (0.2, 1.0, 5.0))]
        print(f"    MH acceptance after burn-in: {', '.join(f'{r[1]:.2f}' for r in runs)}")
        return np.stack([r[0] for r in runs]), None
    if model == "zia":
        d = zia._Design(Y, t, length, perfect)
        out = [zia._gibbs_chain(d, 1.0, 1.0, 1.0, 1.0, ITERATIONS, np.random.default_rng(s)) for s in streams]
    else:
        d = bdap._Design(Y, t, perfect, length, include_tail=True, q_update="full")
        out = [bdap._run_chain(d, 1.0, 1.0, 1.0, 1.0, ITERATIONS, np.random.default_rng(s)) for s in streams]
    out = np.stack(out)
    return out[:, 0], out[:, 1]


def density(x, grid):
    """Gaussian kernel density estimate (Silverman's bandwidth)."""
    x = x[:: max(1, len(x) // 20_000)]
    h = 1.06 * x.std() * len(x) ** -0.2
    z = (grid[:, None] - x[None, :]) / h
    return np.exp(-0.5 * z * z).sum(axis=1) / (len(x) * h * np.sqrt(2 * np.pi))


def draw(case, model, lam, x, path):
    name, sym = LABELS[model]
    cut = int(ITERATIONS * BURN_IN)
    rows = [(lam, r"\lambda", 0.0, None)] + ([(x, sym, 0.0, 1.0)] if x is not None else [])
    fig, axes = plt.subplots(len(rows), 2, figsize=(14, 4.25 * len(rows)), squeeze=False)
    for row, (draws, label, lo, hi) in enumerate(rows):
        ax = axes[row, 0]
        for c in range(CHAINS):
            ax.plot(draws[c], color=COLORS[c], linewidth=0.6, label=f"Chain {c + 1}")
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
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "results" / "archive" / "real_traces_previous"))
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()
    cut = int(ITERATIONS * BURN_IN)
    print(f"{'case':16} {'model':6} {'E[lambda]':>10} {'exact':>9} {'E[p/q]':>7} {'exact':>7} {'R-hat lambda':>13} {'R-hat p/q':>10}")
    for i, track in enumerate(("Track1", "Track2")):
        *data, length = read_track(REPO / "data" / "real" / f"{track}.csv")
        for j, (case, Y, t, perfect) in enumerate(cases(track, *data)):
            if case not in FILE_NAMES:
                continue
            for k, model in enumerate(("zia", "bdap", "poisson")):
                lam, x = gibbs_chains(model, Y, t, perfect, length, [args.seed, i, j, k])
                draw(case, model, lam, x, Path(args.out) / f"{FILE_NAMES[case]}_{LABELS[model][0].replace('-', '')}_trace.png")
                if model == "poisson":
                    print(f"{case:16} {'Poisson':6} {lam[:, cut:].mean():10.5f} {poisson.exact_posterior(Y, t, 1.0, 1.0, length)['lambda_mean']:9.5f} "
                          f"{'':7} {'':7} {gelman_rubin(lam[:, cut:]):13.4f}")
                    continue
                if model == "zia":
                    e = zia.exact_posterior(Y, t, 1.0, 1.0, 1.0, 1.0, length, perfect=perfect)
                    ex = e["p_mean"]
                else:
                    e = bdap.exact_posterior(Y, t, perfect, alpha=1.0, beta=1.0, track_length=length)
                    ex = e["q_mean"]
                print(f"{case:16} {LABELS[model][0]:6} {lam[:, cut:].mean():10.5f} {e['lambda_mean']:9.5f} "
                      f"{x[:, cut:].mean():7.3f} {ex:7.3f} {gelman_rubin(lam[:, cut:]):13.4f} {gelman_rubin(x[:, cut:]):10.4f}")
    print(f"Figures written to {args.out}")


if __name__ == "__main__":
    main()
