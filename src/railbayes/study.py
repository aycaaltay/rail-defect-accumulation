"""
Shared machinery for the simulation studies: CPU detection, a worker pool
that appends results as they arrive, restart support and a settings guard.
"""

import csv
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import pandas as pd


def available_cpus():
    try:
        return len(os.sched_getaffinity(0))                  # respects taskset / container limits (Linux)
    except AttributeError:
        return os.cpu_count() or 1


def find_folder(root, names):
    """First existing folder among `names` under `root`, or None."""
    for name in names:
        if (Path(root) / name).is_dir():
            return Path(root) / name
    return None


def check_run_config(results_dir, cfg, name="run_config.json"):
    """Refuse to mix results produced with different settings in one folder (or one results file)."""
    path = Path(results_dir) / name
    if path.exists():
        old = json.loads(path.read_text())
        diff = {k: (old.get(k), v) for k, v in cfg.items() if old.get(k) != v}
        if diff:
            sys.exit(f"Settings differ from the run recorded in {path}: {diff} (recorded, requested)\n"
                     f"Use the recorded settings, or move the results of that run elsewhere to start over.")
    else:
        path.write_text(json.dumps(cfg, indent=2))


def finished_files(csv_path, key_cols, expected_rows):
    """Input files that already have `expected_rows` distinct result rows."""
    if not Path(csv_path).exists():
        return set()
    done = pd.read_csv(csv_path, usecols=["file", *key_cols], on_bad_lines="skip").drop_duplicates()
    counts = done.groupby("file").size()
    return set(counts[counts >= expected_rows].index)


def run_tasks(tasks, worker, csv_path, columns, workers, label):
    """
    Run `worker(task)` for every task and append its rows to `csv_path`.

    `worker` must return (name, rows, error) and never raise. With workers == 1
    everything runs in this process; otherwise a pool of processes is used.
    Failed tasks are listed next to the results in <name>_errors.csv.
    """
    if not tasks:
        return
    csv_path = Path(csv_path)
    err_path = csv_path.with_name(csv_path.stem.replace("results", "errors") + ".csv")
    new_file = not csv_path.exists()
    start = last_print = time.time()
    n_done = n_err = 0

    pool = multiprocessing.Pool(workers) if workers > 1 else None
    results = pool.imap_unordered(worker, tasks, chunksize=1) if pool else map(worker, tasks)
    try:
        with open(csv_path, "a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            if new_file:
                writer.writeheader()
            for name, rows, error in results:
                n_done += 1
                if error:
                    n_err += 1
                    with open(err_path, "a", newline="") as eh:
                        csv.writer(eh).writerow([name, error])
                else:
                    writer.writerows(rows)
                    fh.flush()
                now = time.time()
                if now - last_print >= 30 or n_done == len(tasks):
                    rate = n_done / (now - start)
                    eta = (len(tasks) - n_done) / rate / 60
                    print(f"[{label}] {n_done}/{len(tasks)} files ({100 * n_done / len(tasks):.1f}%) | "
                          f"{(now - start) / 60:.1f} min elapsed | about {eta:.1f} min left | "
                          f"{n_err} errors", flush=True)
                    last_print = now
    finally:
        if pool:
            pool.terminate()
            pool.join()
    if n_err:
        print(f"[{label}] {n_err} files failed; see {err_path}", flush=True)


def combine_results(results_dir, prefix):
    """Concatenate <prefix>_results_<size>.csv into <prefix>_results_all.csv."""
    results_dir = Path(results_dir)
    all_name = f"{prefix}_results_all.csv"
    parts = [pd.read_csv(p) for p in sorted(results_dir.glob(f"{prefix}_results_*.csv")) if p.name != all_name]
    if not parts:
        return None, 0
    combined = pd.concat(parts, ignore_index=True)
    combined.to_csv(results_dir / all_name, index=False)
    return results_dir / all_name, len(combined)
