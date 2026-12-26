#!/usr/bin/env python3
"""
Online analysis of Track 1: moving-horizon fits for detecting the change point.

    python experiments/one_time/online_real.py

After each new inspection i (from the tenth on), the Poisson baseline, ZIA and
BDA-P are refitted, with the baseline priors and the paper's samplers
(Metropolis-Hastings, Gibbs), to the last ten inspections only (i-9 to i). The
log-likelihood of those ten inspections, averaged over the posterior draws and
divided by ten, is the average log-likelihood per inspection; a sustained drop
signals that the parameters have changed. Each window is fitted as if no
missed defects were carried into it.

Writes results/real/online/online_results.csv and online_moving_horizon.png.
"""

import argparse
import sys
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from railbayes.real_mcmc import fit_data  # noqa: E402
from railbayes.realdata import SEASON_1_ENDS, read_track  # noqa: E402

HORIZON = 10
MODELS = ["poisson", "zia", "bdap"]
STYLE = {"zia": ("ZIA model", "steelblue", "midnightblue"), "bdap": ("BDA-P model", "firebrick", "maroon")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", default="Track1")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--results", default=str(REPO / "results" / "real" / "online"))
    ap.add_argument("--iterations", type=int, default=10_000)
    ap.add_argument("--burn-in", type=float, default=0.6)
    ap.add_argument("--num-chains", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    Y, t, perfect, length = read_track(REPO / "data" / "real" / f"{args.track}.csv")
    day = np.cumsum(t)
    rows = []
    for i in range(args.horizon, len(Y) + 1):
        w = slice(i - args.horizon, i)
        row = {"inspection": i, "day": day[i - 1], "defects_in_window": int(Y[w].sum())}
        for model in MODELS:
            seed = np.random.SeedSequence([args.seed, zlib.crc32(model.encode()), i])
            r = fit_data(Y[w], t[w], perfect[w], length, model, "baseline", args.iterations, args.burn_in,
                         args.num_chains, seed)[0]
            row[f"{model}_loglik_per_inspection"] = r["mean_loglik"] / args.horizon
            row[f"{model}_lambda"] = r["lambda_mean"]
            if model != "poisson":
                row[f"{model}_{r['prob']}"] = r["prob_mean"]
        rows.append(row)
        print(f"{i:3d} day {row['day']:5.0f}  defects {row['defects_in_window']:3d}  "
              + "  ".join(f"{m} {row[f'{m}_loglik_per_inspection']:8.3f}" for m in MODELS))

    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "online_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(15, 9))
    for model, (label, color, edge) in STYLE.items():
        ax.plot(df["inspection"], df[f"{model}_loglik_per_inspection"], ":o", c=color, linewidth=1,
                markeredgecolor=edge, label=label)
    if args.track in SEASON_1_ENDS:
        ax.axvline(SEASON_1_ENDS[args.track], color="red", linestyle=":", linewidth=1.5)
    ax.set_xlabel("Number of inspections")
    ax.set_ylabel("Average log-likelihood per inspection")
    ax.legend()
    fig.savefig(out / "online_moving_horizon.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Written {out / 'online_results.csv'} and {out / 'online_moving_horizon.png'}")


if __name__ == "__main__":
    main()
