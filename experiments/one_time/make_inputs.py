#!/usr/bin/env python3
"""
Generate the simulated inspection files for a study.

    python experiments/one_time/make_inputs.py --model zia
    python experiments/one_time/make_inputs.py --model zia --out /path/outside/the/repository
    python experiments/one_time/make_inputs.py --model bdau --format csv

Writes <out>/Inputs_small (lambda = 0.05 per day per km) and <out>/Inputs_large
(lambda = 5), one file per parameter value and scenario. The default <out> is
data/simulated/<model>, which git ignores. The files are fully determined by
--seed, so the same command recreates the same data on any machine.

Defaults follow the paper: 19 values of p or q (0.05 to 0.95), 30 scenarios,
1000 inspections on a 10-km segment. ZIA intervals are whole days drawn
uniformly from 2 to 9; BDA-P and BDA-U use 5-day intervals.
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from railbayes import simulate  # noqa: E402

LAMBDAS = {"small": 0.05, "large": 5.0}
PROB_VALUES = [round(0.05 * k, 2) for k in range(1, 20)]
R_VALUES = [2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200, 300]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["zia", "bdap", "bdau"])
    ap.add_argument("--out", default=None, help="output folder (default: data/simulated/<model>)")
    ap.add_argument("--lambda-sizes", nargs="+", default=list(LAMBDAS), choices=list(LAMBDAS))
    ap.add_argument("--values", type=float, nargs="+", default=PROB_VALUES,
                    help="values of p (ZIA) or q (BDA-P, BDA-U)")
    ap.add_argument("--r-values", type=int, nargs="+", default=R_VALUES, help="perfect-inspection periods (BDA-P)")
    ap.add_argument("--scenarios", type=int, default=30)
    ap.add_argument("--inspections", type=int, default=1000)
    ap.add_argument("--interval", type=int, default=5, help="days between inspections (BDA-P, BDA-U)")
    ap.add_argument("--interval-range", type=int, nargs=2, default=[2, 9], help="min and max days (ZIA)")
    ap.add_argument("--track-length", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--format", default="xlsx", choices=["xlsx", "csv"])
    ap.add_argument("--overwrite", action="store_true", help="write into folders that already hold files")
    args = ap.parse_args()

    out = Path(args.out) if args.out else REPO / "data" / "simulated" / args.model
    start = time.time()
    for k, size in enumerate(args.lambda_sizes):
        folder = out / f"Inputs_{size}"
        if folder.is_dir() and any(folder.glob("Inspections_*")) and not args.overwrite:
            sys.exit(f"{folder} already holds inspection files. Use --overwrite or another --out.")
        seed = [args.seed, list(LAMBDAS).index(size)]
        common = dict(n_scenarios=args.scenarios, n_inspections=args.inspections, seed=seed, ext=args.format)
        lam = LAMBDAS[size]
        if args.model == "zia":
            n = simulate.generate_zia_inputs(folder, lam, args.track_length, args.values,
                                             interval_range=tuple(args.interval_range), **common)
        elif args.model == "bdau":
            n = simulate.generate_bdau_inputs(folder, lam, args.track_length, args.values,
                                              interval=args.interval, **common)
        else:
            n = simulate.generate_bdap_inputs(folder, lam, args.track_length, args.values, args.r_values,
                                              interval=args.interval, **common)
        print(f"[{size}] lambda = {lam}: {n} files in {folder}", flush=True)
    print(f"Done in {(time.time() - start) / 60:.1f} min (seed {args.seed}).")


if __name__ == "__main__":
    main()
