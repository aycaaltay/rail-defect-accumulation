#!/usr/bin/env python3
"""
LEGACY (kept for comparison, not rerun). Original BDA-U study runner (exact method by default). The paper's results come from
main.py; see the README. Defaults point at results/archive/ so that nothing new is overwritten.

BDA-U simulation study: fit the first s inspections of every file, for every
s and every prior.

Usage
-----
    python experiments/legacy/run_bdau.py                 # all CPUs it can find
    python experiments/legacy/run_bdau.py --workers 1     # strictly sequential, no multiprocessing
    python experiments/legacy/run_bdau.py --limit 10      # quick check on the first 10 files per folder
    python experiments/legacy/run_bdau.py --method nuts --results results/bdau_nuts    # NUTS (paper Algorithm 3)
    python experiments/legacy/run_bdau.py --s-values 2 5 10 50 100

By default each fit draws independently from the exact posterior
(--method exact), which takes milliseconds. --method nuts runs the No-U-Turn
Sampler with --iterations and --burn-in: well under a second per fit when
numba is installed (pip install numba), a few seconds per fit without it.

Inputs are read from data/simulated/bdau/Inputs_small and Inputs_large, with
files named Inspections_q_<100q>_scenario_<s>.xlsx; results go to
results/bdau. The two lambda settings are processed one after the other.

Results are appended to <results>/bdau_results_<size>.csv as each file
finishes, so an interrupted run can be restarted with the same command.
Every fit has its own seed derived from (--seed, lambda setting, q, scenario,
s, prior), so the numbers are identical whatever the number of workers.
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
from railbayes.bdau import HAVE_NUMBA, fit_bdau  # noqa: E402
from railbayes.priors import PRIOR_TYPES, prior_params  # noqa: E402

# =============================================================================
# Study configuration
# =============================================================================

MODEL = "bdau"                     # inputs: data/simulated/<MODEL>/, results: results/<MODEL>/
DATASETS = {                       # lambda is per day per km
    "small": {"folders": ["Inputs_small", "Input_small"], "lambda_true": 0.05},
    "large": {"folders": ["Inputs_large", "Input_large"], "lambda_true": 5.0},
}
TRACK_LENGTH_KM = 10.0
S_VALUES = list(range(2, 21)) + list(range(30, 101, 10))     # number of inspections used: 2..20, 30..100

FILE_PATTERN = re.compile(r"Inspections_q_(\d+)_scenario_(\d+)\.(xlsx|csv)$")

RESULT_COLUMNS = [
    "lambda_size", "prior_type", "s", "scenario", "lambda_true", "q_true",
    "lambda_est", "lambda_ci_lower", "lambda_ci_upper",
    "q_est", "q_ci_lower", "q_ci_upper",
    "alpha", "beta", "v1", "v2", "GR_lambda", "GR_q", "ess_lambda", "ess_q",
    "prior_alpha", "prior_beta", "prior_v1", "prior_v2",
    "method", "step_size", "mean_tree_depth", "divergences", "defects_found", "seconds", "file",
]


# =============================================================================
# One input file -> one result row per (s, prior)
# =============================================================================

def read_inspections(path):
    cols = ["q", "Inspection", "Interval", "Defects_Found"]
    path = Path(path)
    df = pd.read_csv(path, usecols=cols) if path.suffix == ".csv" else pd.read_excel(path, usecols=cols)
    return df.sort_values("Inspection").reset_index(drop=True)


def fit_file(task):
    """Runs in a worker process. Never raises: errors are returned to the parent."""
    path, size, lambda_true, priors, s_values, cfg = task
    name = Path(path).name
    try:
        q_pct, scen = (int(x) for x in FILE_PATTERN.search(name).groups()[:2])
        df = read_inspections(path)
        if len(df) < max(s_values):
            raise ValueError(f"file has {len(df)} inspections, fewer than the largest s ({max(s_values)})")
        q_true = float(df["q"].iloc[0])
        Y_all = df["Defects_Found"].to_numpy()
        t_all = df["Interval"].to_numpy(dtype=float)

        rows = []
        for s in s_values:
            Y, t = Y_all[:s], t_all[:s]
            no_perfect = np.zeros(s, dtype=bool)
            for prior in priors:
                start = time.perf_counter()
                a0, b0, v10, v20 = prior_params(prior, Y, t, no_perfect, TRACK_LENGTH_KM, q_true, cfg["strong_q"])
                seed = np.random.SeedSequence(
                    [cfg["seed"], zlib.crc32(size.encode()), q_pct, scen, s, zlib.crc32(prior.encode())])
                res = fit_bdau(Y, t, alpha=a0, beta=b0, v1=v10, v2=v20, track_length=TRACK_LENGTH_KM,
                               method=cfg["method"], num_chains=cfg["chains"],
                               num_iterations=cfg["iterations"], burn_in=cfg["burn_in"], seed=seed)
                rows.append({
                    "lambda_size": size, "prior_type": prior, "s": s, "scenario": scen,
                    "lambda_true": lambda_true, "q_true": q_true,
                    "lambda_est": res["lambda_mean"],
                    "lambda_ci_lower": res["lambda_ci_lower"], "lambda_ci_upper": res["lambda_ci_upper"],
                    "q_est": res["q_mean"],
                    "q_ci_lower": res["q_ci_lower"], "q_ci_upper": res["q_ci_upper"],
                    "alpha": res["alpha"], "beta": res["beta"], "v1": res["v1"], "v2": res["v2"],
                    "GR_lambda": res["gr_lambda"], "GR_q": res["gr_q"],
                    "ess_lambda": round(res["ess_lambda"], 1), "ess_q": round(res["ess_q"], 1),
                    "prior_alpha": a0, "prior_beta": b0, "prior_v1": v10, "prior_v2": v20,
                    "method": res["method"], "step_size": res.get("step_size", np.nan),
                    "mean_tree_depth": res.get("mean_tree_depth", np.nan),
                    "divergences": res.get("divergences", np.nan),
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
    ap.add_argument("--s-values", type=int, nargs="+", default=S_VALUES,
                    help="numbers of inspections to use (default: 2..20, then 30..100 in steps of 10)")
    ap.add_argument("--method", default="exact", choices=["exact", "nuts", "gibbs"],
                    help="exact: independent draws from the exact posterior (default); "
                         "nuts: No-U-Turn Sampler; gibbs: data-augmentation Gibbs sampler")
    ap.add_argument("--iterations", type=int, default=10_000)
    ap.add_argument("--burn-in", type=float, default=0.4, help="fraction of each chain used as warm-up")
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--strong-q", default="mle", choices=["mle", "uniform", "true"],
                    help="centre of the strong prior for q (see railbayes/priors.py)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N files per folder")
    args = ap.parse_args()

    s_values = sorted(set(args.s_values))
    cpus = study.available_cpus()
    workers = cpus if args.workers is None else max(1, args.workers)
    results_dir = Path(args.results)
    results_dir.mkdir(parents=True, exist_ok=True)

    cfg = {"method": args.method, "iterations": args.iterations, "burn_in": args.burn_in, "chains": args.chains,
           "seed": args.seed, "strong_q": args.strong_q, "track_length_km": TRACK_LENGTH_KM}
    if args.method == "nuts":
        cfg["nuts_backend"] = "numba" if HAVE_NUMBA else "numpy"
    study.check_run_config(results_dir, cfg)

    print(f"CPUs available: {cpus} | workers: {workers} "
          f"({'sequential' if workers == 1 else 'parallel'})")
    print(f"Settings: {cfg}")
    print(f"s values: {s_values}", flush=True)
    if args.method == "nuts":
        if HAVE_NUMBA:
            # compile once here so that the workers load the cached machine code
            fit_bdau(np.array([1, 2, 1]), np.full(3, 5.0), num_iterations=50, seed=0)
            print("NUTS: compiled sampler (numba)", flush=True)
        else:
            print("NUTS: numba is not installed, using the NumPy sampler, which is many times slower.\n"
                  "      Install it with: pip install numba", flush=True)

    start = time.time()
    fits_per_file = len(s_values) * len(args.priors)
    for size in args.lambda_sizes:
        ds = DATASETS[size]
        folder = study.find_folder(args.inputs_root, ds["folders"])
        if folder is None:
            print(f"\n[{size}] no {ds['folders'][0]} folder in {args.inputs_root} (skipped)", flush=True)
            continue
        csv_path = results_dir / f"{MODEL}_results_{size}.csv"
        files = list_inputs(folder)[:args.limit]
        done = study.finished_files(csv_path, ["prior_type", "s"], fits_per_file)
        todo = [p for p in files if p.name not in done]
        print(f"\n[{size}] lambda = {ds['lambda_true']}/day/km | {folder}: {len(files)} files "
              f"({fits_per_file} fits each), {len(files) - len(todo)} already done, {len(todo)} to run", flush=True)
        tasks = [(str(p), size, ds["lambda_true"], args.priors, s_values, cfg) for p in todo]
        study.run_tasks(tasks, fit_file, csv_path, RESULT_COLUMNS, workers, size)

    path, n = study.combine_results(results_dir, MODEL)
    if path:
        print(f"\nDone in {(time.time() - start) / 60:.1f} min. {n} rows in {path}", flush=True)


if __name__ == "__main__":
    main()
