#!/usr/bin/env python3
"""
Trace plots for BDA-U: the standard Gibbs sampler (fails) next to NUTS.

    python experiments/one_time/fig_bdau_sampler_traces.py
    python experiments/one_time/fig_bdau_sampler_traces.py --input data/simulated/bdau/Inputs_small/<file>.xlsx

Without --input, one data set is simulated (seeded) with the settings below.
Writes results/bdau/figures/sampler_traces.png and prints the estimates of
each sampler beside the exact posterior.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from railbayes.reporting import CHAIN_COLORS, GRID, INK, INK_SOFT  # noqa: E402  (sets the headless backend and plot style)
import matplotlib.pyplot as plt  # noqa: E402
from railbayes.bdau import exact_posterior, fit_bdau  # noqa: E402
from railbayes.bdau_naive_gibbs import fit_bdau_naive_gibbs  # noqa: E402
from railbayes.simulate import simulate_inspections  # noqa: E402



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=None, help="inspection file (xlsx or csv); default: simulate")
    ap.add_argument("--lam", type=float, default=0.05, help="true lambda per day per km")
    ap.add_argument("--q", type=float, default=0.5, help="true q (read from the file when --input is given)")
    ap.add_argument("--n-inspections", type=int, default=1000)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--track-length", type=float, default=10.0)
    ap.add_argument("--iterations", type=int, default=10_000)
    ap.add_argument("--burn-in", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--out", default=str(REPO / "results" / "bdau" / "figures" / "sampler_traces.png"))
    args = ap.parse_args()

    if args.input:
        path = Path(args.input)
        df = pd.read_csv(path) if path.suffix == ".csv" else pd.read_excel(path)
        df = df.sort_values("Inspection").head(args.n_inspections)
        Y, t, q_true = df["Defects_Found"].to_numpy(), df["Interval"].to_numpy(dtype=float), float(df["q"].iloc[0])
    else:
        t = np.full(args.n_inspections, args.interval)
        _, Y = simulate_inspections(args.lam * args.track_length, args.q, np.zeros(len(t), dtype=bool), t,
                                    np.random.default_rng(args.seed))
        q_true = args.q

    common = dict(track_length=args.track_length, num_iterations=args.iterations, burn_in=args.burn_in, seed=args.seed)
    naive = fit_bdau_naive_gibbs(Y, t, **common)
    nuts = fit_bdau(Y, t, method="nuts", **common)
    exact = exact_posterior(Y, t, track_length=args.track_length)

    n_burn = int(round(args.iterations * args.burn_in))
    panels = [
        ("Standard Gibbs sampler", np.arange(args.iterations), naive["trace_lambda"], naive["trace_q"]),
        ("NUTS (after warm-up)", np.arange(n_burn, args.iterations), nuts["chains_lambda"], nuts["chains_q"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, sharey="row")
    for col, (title, x, lam_tr, q_tr) in enumerate(panels):
        for row, (trace, truth, label) in enumerate([(lam_tr, args.lam, "λ (per day·km)"), (q_tr, q_true, "$q$")]):
            ax = axes[row, col]
            for c, chain in enumerate(trace):
                ax.plot(x, chain, color=CHAIN_COLORS[c % 2], linewidth=0.6, label=f"Chain {c + 1}")
            ax.axhline(truth, color=INK, linewidth=1.2, linestyle="--", label="True value")
            ax.axvline(n_burn, color=INK_SOFT, linewidth=0.8, linestyle=":")
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_yscale("log")
                ax.set_title(title, loc="left")
            else:
                ax.set_ylim(0, 1)
                ax.set_xlabel("Iteration")
            if col == 0:
                ax.set_ylabel(label)
    axes[1, 0].annotate("end of burn-in", (n_burn, 0.97), xytext=(-4, 0), textcoords="offset points",
                        ha="right", va="top", fontsize=8, color=INK_SOFT)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(0.99, 1.0))
    for line in leg.get_lines()[:2]:
        line.set_linewidth(2.0)
    fig.suptitle(f"BDA-U posterior sampling, true λ = {args.lam:g}, $q$ = {q_true:g}, "
                 f"{len(Y)} inspections", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")

    print(f"True values: lambda = {args.lam:g}, q = {q_true:g}; {len(Y)} inspections, {int(Y.sum())} defects found\n")
    print(f"{'':16}{'E[lambda]':>11}{'E[q]':>9}{'95% interval for q':>24}{'R-hat q':>10}")
    print(f"{'Exact posterior':16}{exact['lambda_mean']:11.4f}{exact['q_mean']:9.3f}"
          f"{'[%.3f, %.3f]' % (exact['q_ci_lower'], exact['q_ci_upper']):>24}{'':>10}")
    for name, r in (("NUTS", nuts), ("Standard Gibbs", naive)):
        print(f"{name:16}{r['lambda_mean']:11.4f}{r['q_mean']:9.3f}"
              f"{'[%.3f, %.3f]' % (r['q_ci_lower'], r['q_ci_upper']):>24}{r['gr_q']:10.3f}")
    print(f"\nFigure written to {out}")


if __name__ == "__main__":
    main()
