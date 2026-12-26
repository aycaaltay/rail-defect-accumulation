#!/usr/bin/env python3
"""
LEGACY (kept for comparison, not rerun). Original ZIA analysis of the runner's results. The paper's results come from
main.py; see the README. Defaults point at results/archive/ so that nothing new is overwritten.

Statistics and figures for the ZIA simulation study.

    python experiments/legacy/analyze_zia.py

Reads results/zia/zia_results_<size>.csv written by run_zia.py and writes,
under results/zia/analysis:

    summary_overall.csv   one row per (lambda, prior): the headline numbers
    summary_by_cell.csv   one row per (lambda, prior, p)
    metrics_by_p.png      error and coverage of lambda and p against the true p,
                          one line per prior, one row of panels per lambda
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from railbayes import reporting as rp  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(REPO / "results" / "archive" / "zia_exact"))
    ap.add_argument("--out", default=None, help="default: <results>/analysis")
    args = ap.parse_args()

    out = Path(args.out or Path(args.results) / "analysis")
    df = rp.load_results(args.results, "zia", prob="p").drop_duplicates(
        ["lambda_size", "file", "prior_type"], keep="last")
    overall, cell, _ = rp.summary_tables(df, None, out, prob="p")
    rp.lines_by_true_value(cell, "p", out / "metrics_by_p.png")

    print(f"{len(df)} fits loaded from {args.results}\n")
    rp.print_overall(overall, prob="p")
    print(f"\nWrote 2 summary tables and metrics_by_p.png to {out}")


if __name__ == "__main__":
    main()
