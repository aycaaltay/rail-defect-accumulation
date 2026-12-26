#!/usr/bin/env python3
"""
LEGACY (kept for comparison, not rerun). Original BDA-U analysis of the runner's results. The paper's results come from
main.py; see the README. Defaults point at results/archive/ so that nothing new is overwritten.

Statistics and figures for the BDA-U simulation study.

    python experiments/legacy/analyze_bdau.py

Reads results/bdau/bdau_results_<size>.csv written by run_bdau.py and writes,
under results/bdau/analysis:

    summary_overall.csv   one row per (lambda, prior): the headline numbers
    summary_by_cell.csv   one row per (lambda, prior, q, s)
    summary_by_s.csv      one row per (lambda, prior, s), averaged over q
    heatmaps/             q (rows) x s (columns) for coverage of lambda and q,
                          MAPE of lambda, MAE of q; one file per lambda and prior
    sensitivity_s<s>_q<q>.png   prior sensitivity at a fixed number of inspections
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from railbayes import reporting as rp  # noqa: E402

XCOL, XLABEL, XSYMBOL = "s", "Number of inspections $s$", "$s$"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(REPO / "results" / "archive" / "bdau_exact"))
    ap.add_argument("--out", default=None, help="default: <results>/analysis")
    ap.add_argument("--sens-s", type=int, default=100, help="s used for the prior-sensitivity figures")
    ap.add_argument("--sens-q", type=float, nargs="+", default=[0.2, 0.5, 0.8])
    args = ap.parse_args()

    out = Path(args.out or Path(args.results) / "analysis")
    df = rp.load_results(args.results, "bdau").drop_duplicates(["lambda_size", "file", "s", "prior_type"], keep="last")
    overall, cell, _ = rp.summary_tables(df, XCOL, out)

    n_heat = rp.make_heatmaps(cell, XCOL, XLABEL, out / "heatmaps")
    n_sens = sum(rp.sensitivity_plot(cell, XCOL, args.sens_s, XSYMBOL, q, out / f"sensitivity_s{args.sens_s}_q{q:g}.png")
                 for q in args.sens_q)

    print(f"{len(df)} fits loaded from {args.results}\n")
    rp.print_overall(overall)
    print(f"\nWrote 3 summary tables, {n_heat} heatmaps and {n_sens} sensitivity figures to {out}")


if __name__ == "__main__":
    main()
