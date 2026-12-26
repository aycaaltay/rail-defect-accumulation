#!/usr/bin/env python3
"""
LEGACY (kept for comparison, not rerun). Original ZIA study runner (exact method by default). The paper's results come from
main.py; see the README. Defaults point at results/archive/ so that nothing new is overwritten.

ZIA simulation study: fit every inspection file under every prior.

Usage
-----
    python experiments/legacy/run_zia.py                 # all CPUs it can find
    python experiments/legacy/run_zia.py --workers 1     # strictly sequential, no multiprocessing
    python experiments/legacy/run_zia.py --limit 20      # quick check on the first 20 files per folder
    python experiments/legacy/run_zia.py --method gibbs --results results/zia_gibbs   # Algorithm 1

By default each fit draws independently from the exact posterior
(--method exact). --method gibbs runs the Gibbs sampler of Algorithm 1 with
--iterations and --burn-in.

Inputs are read from data/simulated/zia/Inputs_small and Inputs_large, with
files named Inspections_p_<100p>_scenario_<s>.xlsx (create them with
experiments/make_inputs.py --model zia); results go to results/zia.

Results are appended to <results>/zia_results_<size>.csv as each file
finishes, so an interrupted run can be restarted with the same command.
Every fit has its own seed derived from (--seed, lambda setting, p, scenario,
prior), so the numbers are identical whatever the number of workers.
"""

import os

# One thread per process: the parallelism comes from the worker pool.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from railbayes import study  # noqa: E402
from railbayes.priors import PRIOR_TYPES, prior_params  # noqa: E402
from railbayes.zia import fit_zia, p_mle  # noqa: E402

# =============================================================================
# Study configuration
# =============================================================================

MODEL = "zia"                      # inputs: data/simulated/<MODEL>/, results: results/<MODEL>/
DATASETS = {                       # lambda is per day per km
    "small": {"folders": ["Inputs_small", "Input_small"], "lambda_true": 0.05},
    "large": {"folders": ["Inputs_large", "Input_large"], "lambda_true": 5.0},
}
TRACK_LENGTH_KM = 10.0

FILE_PATTERN = re.compile(r"Inspections_p_(\d+)_scenario_(\d+)\.(xlsx|csv)$")

RESULT_COLUMNS = [
    "lambda_size", "prior_type", "scenario", "lambda_true", "p_true",
    "lambda_est", "lambda_ci_lower", "lambda_ci_upper",
    "p_est", "p_ci_lower", "p_ci_upper",
    "alpha", "beta", "u1", "u2", "GR_lambda", "GR_p", "ess_lambda", "ess_p",
    "prior_alpha", "prior_beta", "prior_u1", "prior_u2",
    "method", "n_inspections", "n_closed_cycles", "open_cycle_length", "defects_found", "seconds", "file",
]


# =============================================================================
# One input file -> one result row per prior
# =============================================================================

def read_inspections(path):
    cols = ["p", "Inspection", "Interval", "Defects_Found"]
    path = Path(path)
    df = pd.read_csv(path, usecols=cols) if path.suffix == ".csv" else pd.read_excel(path, usecols=cols)
    return df.sort_values("Inspection").reset_index(drop=True)


def fit_file(task):
    """Runs in a worker process. Never raises: errors are returned to the parent."""
    path, size, lambda_true, priors, cfg = task
    name = Path(path).name
    try:
        p_pct, scen = (int(x) for x in FILE_PATTERN.search(name).groups()[:2])
        df = read_inspections(path)
        Y = df["Defects_Found"].to_numpy()
        t = df["Interval"].to_numpy(dtype=float)
        p_true = float(df["p"].iloc[0])

        rows = []
        for prior in priors:
            start = time.perf_counter()
            a0, b0, u10, u20 = prior_params(prior, Y, t, None, TRACK_LENGTH_KM, p_true, cfg["strong_p"],
                                            prob_mle=lambda: p_mle(Y, t, TRACK_LENGTH_KM))
            seed = np.random.SeedSequence(
                [cfg["seed"], zlib.crc32(size.encode()), p_pct, scen, zlib.crc32(prior.encode())])
            res = fit_zia(Y, t, alpha=a0, beta=b0, u1=u10, u2=u20, track_length=TRACK_LENGTH_KM,
                          method=cfg["method"], num_chains=cfg["chains"],
                          num_iterations=cfg["iterations"], burn_in=cfg["burn_in"], seed=seed)
            rows.append({
                "lambda_size": size, "prior_type": prior, "scenario": scen,
                "lambda_true": lambda_true, "p_true": p_true,
                "lambda_est": res["lambda_mean"],
                "lambda_ci_lower": res["lambda_ci_lower"], "lambda_ci_upper": res["lambda_ci_upper"],
                "p_est": res["p_mean"],
                "p_ci_lower": res["p_ci_lower"], "p_ci_upper": res["p_ci_upper"],
                "alpha": res["alpha"], "beta": res["beta"], "u1": res["u1"], "u2": res["u2"],
                "GR_lambda": res["gr_lambda"], "GR_p": res["gr_p"],
                "ess_lambda": round(res["ess_lambda"], 1), "ess_p": round(res["ess_p"], 1),
                "prior_alpha": a0, "prior_beta": b0, "prior_u1": u10, "prior_u2": u20,
                "method": res["method"], "n_inspections": len(Y),
                "n_closed_cycles": res["n_closed_cycles"], "open_cycle_length": res["open_cycle_length"],
                "defects_found": int(Y.sum()),
                "seconds": round(time.perf_counter() - start, 3), "file": name,
            })
        return name, rows, None
    except Exception as exc:                                 # keep a long run alive
        return name, [], f"{type(exc).__name__}: {exc}"


# =============================================================================
# Driver
# =============================================================================

def list_inputs(folder):
    files = []
    for p in Path(folder).iterdir():
        m = FILE_PATTERN.search(p.name)
        if m:
            files.append((int(m.group(1)), int(m.group(2)), p))
    return [p for *_, p in sorted(files)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs-root", default=str(REPO / "data" / "simulated" / MODEL),
                    help="folder that contains Inputs_small and Inputs_large")
    ap.add_argument("--results", default=str(REPO / "results" / "archive" / f"{MODEL}_exact"), help="output folder")
    ap.add_argument("--workers", type=int, default=None,
                    help="worker processes (default: every CPU available; 1 = sequential)")
    ap.add_argument("--lambda-sizes", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--priors", nargs="+", default=PRIOR_TYPES, choices=PRIOR_TYPES)
    ap.add_argument("--method", default="exact", choices=["exact", "gibbs"],
                    help="exact: independent draws from the exact posterior (default); "
                         "gibbs: the Gibbs sampler of Algorithm 1")
    ap.add_argument("--iterations", type=int, default=10_000)
    ap.add_argument("--burn-in", type=float, default=0.4, help="fraction of each chain discarded")
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--strong-p", default="mle", choices=["mle", "uniform", "true"],
                    help="centre of the strong prior for p (see railbayes/priors.py)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N files per folder")
    args = ap.parse_args()

    cpus = study.available_cpus()
    workers = cpus if args.workers is None else max(1, args.workers)
    results_dir = Path(args.results)
    results_dir.mkdir(parents=True, exist_ok=True)

    cfg = {"method": args.method, "iterations": args.iterations, "burn_in": args.burn_in, "chains": args.chains,
           "seed": args.seed, "strong_p": args.strong_p, "track_length_km": TRACK_LENGTH_KM}
    study.check_run_config(results_dir, cfg)

    print(f"CPUs available: {cpus} | workers: {workers} "
          f"({'sequential' if workers == 1 else 'parallel'})")
    print(f"Settings: {cfg}", flush=True)

    start = time.time()
    for size in args.lambda_sizes:
        ds = DATASETS[size]
        folder = study.find_folder(args.inputs_root, ds["folders"])
        if folder is None:
            print(f"\n[{size}] no {ds['folders'][0]} folder in {args.inputs_root} (skipped)", flush=True)
            continue
        csv_path = results_dir / f"{MODEL}_results_{size}.csv"
        files = list_inputs(folder)[:args.limit]
        done = study.finished_files(csv_path, ["prior_type"], len(args.priors))
        todo = [p for p in files if p.name not in done]
        print(f"\n[{size}] lambda = {ds['lambda_true']}/day/km | {folder}: {len(files)} files, "
              f"{len(files) - len(todo)} already done, {len(todo)} to run", flush=True)
        tasks = [(str(p), size, ds["lambda_true"], args.priors, cfg) for p in todo]
        study.run_tasks(tasks, fit_file, csv_path, RESULT_COLUMNS, workers, size)

    path, n = study.combine_results(results_dir, MODEL)
    if path:
        print(f"\nDone in {(time.time() - start) / 60:.1f} min. {n} rows in {path}", flush=True)


if __name__ == "__main__":
    main()
