#!/usr/bin/env python3
"""
LEGACY (kept for comparison, not rerun). Original BDA-P analysis of the runner's results. The paper's results come from
main.py; see the README. Defaults point at results/archive/ so that nothing new is overwritten.

Statistics and figures for the BDA-P simulation study.

    python experiments/legacy/analyze_bdap.py

Reads results/bdap/bdap_results_<size>.csv written by run_bdap.py and writes,
under results/bdap/analysis:

    summary_overall.csv      one row per (lambda, prior): the headline numbers
    summary_by_cell.csv      one row per (lambda, prior, q, r)
    summary_by_max_insp.csv  one row per (lambda, prior, r), averaged over q, with regret
    heatmaps/                q (rows) x r (columns) for coverage of lambda and q,
                             MAPE of lambda, MAE of q; one file per lambda and prior
    regret_q_mae.png         average regret of the q error by r
    sensitivity_r<r>_q<q>.png   prior sensitivity at a fixed r
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from railbayes import reporting as rp  # noqa: E402

XCOL, XLABEL, XSYMBOL = "max_insp", "Perfect-inspection period $r$", "$r$"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(REPO / "results" / "archive" / "bdap_exact"))
    ap.add_argument("--out", default=None, help="default: <results>/analysis")
    ap.add_argument("--sens-r", type=int, default=6, help="r used for the prior-sensitivity figures")
    ap.add_argument("--sens-q", type=float, nargs="+", default=[0.2, 0.5, 0.8])
    ap.add_argument("--regret-prior", default="baseline", choices=rp.PRIOR_ORDER)
    args = ap.parse_args()

    out = Path(args.out or Path(args.results) / "analysis")
    df = rp.load_results(args.results, "bdap").drop_duplicates(["lambda_size", "file", "prior_type"], keep="last")
    overall, cell, by_x = rp.summary_tables(df, XCOL, out)

    n_heat = rp.make_heatmaps(cell, XCOL, XLABEL, out / "heatmaps")
    rp.regret_plot(by_x, XCOL, XLABEL, XSYMBOL, args.regret_prior, out / "regret_q_mae.png")
    n_sens = sum(rp.sensitivity_plot(cell, XCOL, args.sens_r, XSYMBOL, q, out / f"sensitivity_r{args.sens_r}_q{q:g}.png")
                 for q in args.sens_q)

    print(f"{len(df)} fits loaded from {args.results}\n")
    rp.print_overall(overall)
    print(f"\nWrote 3 summary tables, {n_heat} heatmaps, the regret figure and "
          f"{n_sens} sensitivity figures to {out}")


if __name__ == "__main__":
    main()
