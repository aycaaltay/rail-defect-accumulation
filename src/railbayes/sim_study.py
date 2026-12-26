"""
Simulation studies with the paper's samplers.

    zia    Gibbs sampler of Algorithm 1, every p file
    bdap   Gibbs sampler of Algorithm 2, every (q, r) file; r is the perfect-inspection
           period, read from the file name (..._mi_<r>_...)
    bdau   No-U-Turn Sampler (Algorithm 3), the first s inspections of every q file,
           s = 2..20, 30..100

One call runs one model, one lambda setting ("small" = 0.05, "large" = 5 per day
per km) and one prior over all of its input files, 30 scenarios each, on every
CPU available, and writes to results/<model>/Inputs_<lambda>/:

    <model>_<prior>_results.csv      one row per fit, appended as fits finish
    <model>_<prior>_run_config.json  the settings; a later run must use the same ones
    <model>_<prior>_errors.csv       files that failed, if any
    summary_overall.csv, summary_by_cell.csv, summary_by_<r|s>.csv
                                     over every prior present in the folder
    figures/                         ZIA: error and coverage against the true p;
                                     BDA-P, BDA-U: heatmaps of the error and coverage
                                     by (q, r) or (q, s), one per prior; the
                                     prior-comparison figures once all three priors are there

A stopped run continues where it stopped. Every fit has its own seed derived
from (seed, lambda setting, true probability, r or s, scenario, prior), as in
the original studies, so the results do not depend on the number of workers
and fits already in the results file are reproduced exactly by a rerun.
"""

import re
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import reporting as rp
from . import study
from .bdap import fit_bdap
from .bdau import HAVE_NUMBA, fit_bdau
from .priors import PRIOR_TYPES, prior_params
from .realdata import REPO
from .zia import fit_zia, p_mle

DATASETS = {"small": 0.05, "large": 5.0}                     # lambda per day per km
TRACK_LENGTH_KM = 10.0                                       # the files hold counts for the whole 10-km segment
S_VALUES = list(range(2, 21)) + list(range(30, 101, 10))     # BDA-U: numbers of inspections used
SENSITIVITY_Q = [0.2, 0.5, 0.8]
RESULTS_ROOT = REPO / "results"
INPUTS_ROOT = REPO / "data" / "simulated"

ZIA_COLUMNS = [
    "lambda_size", "prior_type", "scenario", "lambda_true", "p_true",
    "lambda_est", "lambda_ci_lower", "lambda_ci_upper",
    "p_est", "p_ci_lower", "p_ci_upper",
    "alpha", "beta", "u1", "u2", "GR_lambda", "GR_p", "ess_lambda", "ess_p",
    "prior_alpha", "prior_beta", "prior_u1", "prior_u2",
    "method", "n_inspections", "n_closed_cycles", "open_cycle_length", "defects_found", "seconds", "file",
]
BDAP_COLUMNS = [
    "lambda_size", "prior_type", "max_insp", "scenario", "lambda_true", "q_true",
    "lambda_est", "lambda_ci_lower", "lambda_ci_upper",
    "q_est", "q_ci_lower", "q_ci_upper",
    "alpha", "beta", "v1", "v2", "GR_lambda", "GR_q",
    "prior_alpha", "prior_beta", "prior_v1", "prior_v2",
    "method", "n_inspections", "n_cycles", "n_tail", "seconds", "file",
]
BDAU_COLUMNS = [
    "lambda_size", "prior_type", "s", "scenario", "lambda_true", "q_true",
    "lambda_est", "lambda_ci_lower", "lambda_ci_upper",
    "q_est", "q_ci_lower", "q_ci_upper",
    "alpha", "beta", "v1", "v2", "GR_lambda", "GR_q", "ess_lambda", "ess_q",
    "prior_alpha", "prior_beta", "prior_v1", "prior_v2",
    "method", "step_size", "mean_tree_depth", "divergences", "defects_found", "seconds", "file",
]


def read_inspections(path, prob):
    cols = [prob, "Inspection", "Interval", "Defects_Found"]
    path = Path(path)
    df = pd.read_csv(path, usecols=cols) if path.suffix == ".csv" else pd.read_excel(path, usecols=cols)
    return df.sort_values("Inspection").reset_index(drop=True)


# =============================================================================
# One input file -> its result rows (these run in worker processes and never raise)
# =============================================================================

def fit_zia_file(task):
    path, size, lambda_true, prior, cfg = task
    name = Path(path).name
    try:
        p_pct, scen = (int(x) for x in MODELS["zia"]["pattern"].match(name).groups()[:2])
        df = read_inspections(path, "p")
        Y, t = df["Defects_Found"].to_numpy(), df["Interval"].to_numpy(dtype=float)
        p_true = float(df["p"].iloc[0])
        start = time.perf_counter()
        a0, b0, u10, u20 = prior_params(prior, Y, t, None, TRACK_LENGTH_KM, p_true, "mle",
                                        prob_mle=lambda: p_mle(Y, t, TRACK_LENGTH_KM))
        seed = np.random.SeedSequence([cfg["seed"], zlib.crc32(size.encode()), p_pct, scen, zlib.crc32(prior.encode())])
        res = fit_zia(Y, t, alpha=a0, beta=b0, u1=u10, u2=u20, track_length=TRACK_LENGTH_KM, method="gibbs",
                      num_chains=cfg["chains"], num_iterations=cfg["iterations"], burn_in=cfg["burn_in"], seed=seed)
        row = {
            "lambda_size": size, "prior_type": prior, "scenario": scen, "lambda_true": lambda_true, "p_true": p_true,
            "lambda_est": res["lambda_mean"], "lambda_ci_lower": res["lambda_ci_lower"],
            "lambda_ci_upper": res["lambda_ci_upper"],
            "p_est": res["p_mean"], "p_ci_lower": res["p_ci_lower"], "p_ci_upper": res["p_ci_upper"],
            "alpha": res["alpha"], "beta": res["beta"], "u1": res["u1"], "u2": res["u2"],
            "GR_lambda": res["gr_lambda"], "GR_p": res["gr_p"],
            "ess_lambda": round(res["ess_lambda"], 1), "ess_p": round(res["ess_p"], 1),
            "prior_alpha": a0, "prior_beta": b0, "prior_u1": u10, "prior_u2": u20,
            "method": res["method"], "n_inspections": len(Y),
            "n_closed_cycles": res["n_closed_cycles"], "open_cycle_length": res["open_cycle_length"],
            "defects_found": int(Y.sum()), "seconds": round(time.perf_counter() - start, 3), "file": name,
        }
        return name, [row], None
    except Exception as exc:                                 # keep a long run alive
        return name, [], f"{type(exc).__name__}: {exc}"


def fit_bdap_file(task):
    path, size, lambda_true, prior, cfg = task
    name = Path(path).name
    try:
        q_pct, r, scen = (int(x) for x in MODELS["bdap"]["pattern"].match(name).groups()[:3])
        df = read_inspections(path, "q")
        Y, t = df["Defects_Found"].to_numpy(), df["Interval"].to_numpy(dtype=float)
        perfect = (df["Inspection"].to_numpy() % r) == 0
        q_true = float(df["q"].iloc[0])
        start = time.perf_counter()
        a0, b0, v10, v20 = prior_params(prior, Y, t, perfect, TRACK_LENGTH_KM, q_true, "mle")
        seed = np.random.SeedSequence(
            [cfg["seed"], zlib.crc32(size.encode()), q_pct, r, scen, zlib.crc32(prior.encode())])
        res = fit_bdap(Y, t, perfect, alpha=a0, beta=b0, v1=v10, v2=v20, track_length=TRACK_LENGTH_KM,
                       num_chains=cfg["chains"], num_iterations=cfg["iterations"], burn_in=cfg["burn_in"],
                       include_tail=True, q_update="full", method="gibbs", seed=seed)
        row = {
            "lambda_size": size, "prior_type": prior, "max_insp": r, "scenario": scen,
            "lambda_true": lambda_true, "q_true": q_true,
            "lambda_est": res["lambda_mean"], "lambda_ci_lower": res["lambda_ci_lower"],
            "lambda_ci_upper": res["lambda_ci_upper"],
            "q_est": res["q_mean"], "q_ci_lower": res["q_ci_lower"], "q_ci_upper": res["q_ci_upper"],
            "alpha": res["alpha"], "beta": res["beta"], "v1": res["v1"], "v2": res["v2"],
            "GR_lambda": res["gr_lambda"], "GR_q": res["gr_q"],
            "prior_alpha": a0, "prior_beta": b0, "prior_v1": v10, "prior_v2": v20,
            "method": "gibbs", "n_inspections": len(Y), "n_cycles": res["n_blocks"], "n_tail": res["n_tail"],
            "seconds": round(time.perf_counter() - start, 3), "file": name,
        }
        return name, [row], None
    except Exception as exc:
        return name, [], f"{type(exc).__name__}: {exc}"


def fit_bdau_file(task):
    path, size, lambda_true, prior, cfg = task
    name = Path(path).name
    try:
        q_pct, scen = (int(x) for x in MODELS["bdau"]["pattern"].match(name).groups()[:2])
        df = read_inspections(path, "q")
        if len(df) < max(S_VALUES):
            raise ValueError(f"file has {len(df)} inspections, fewer than the largest s ({max(S_VALUES)})")
        q_true = float(df["q"].iloc[0])
        Y_all, t_all = df["Defects_Found"].to_numpy(), df["Interval"].to_numpy(dtype=float)
        rows = []
        for s in S_VALUES:
            Y, t = Y_all[:s], t_all[:s]
            start = time.perf_counter()
            a0, b0, v10, v20 = prior_params(prior, Y, t, np.zeros(s, dtype=bool), TRACK_LENGTH_KM, q_true, "mle")
            seed = np.random.SeedSequence(
                [cfg["seed"], zlib.crc32(size.encode()), q_pct, scen, s, zlib.crc32(prior.encode())])
            res = fit_bdau(Y, t, alpha=a0, beta=b0, v1=v10, v2=v20, track_length=TRACK_LENGTH_KM, method="nuts",
                           num_chains=cfg["chains"], num_iterations=cfg["iterations"], burn_in=cfg["burn_in"],
                           seed=seed)
            rows.append({
                "lambda_size": size, "prior_type": prior, "s": s, "scenario": scen,
                "lambda_true": lambda_true, "q_true": q_true,
                "lambda_est": res["lambda_mean"], "lambda_ci_lower": res["lambda_ci_lower"],
                "lambda_ci_upper": res["lambda_ci_upper"],
                "q_est": res["q_mean"], "q_ci_lower": res["q_ci_lower"], "q_ci_upper": res["q_ci_upper"],
                "alpha": res["alpha"], "beta": res["beta"], "v1": res["v1"], "v2": res["v2"],
                "GR_lambda": res["gr_lambda"], "GR_q": res["gr_q"],
                "ess_lambda": round(res["ess_lambda"], 1), "ess_q": round(res["ess_q"], 1),
                "prior_alpha": a0, "prior_beta": b0, "prior_v1": v10, "prior_v2": v20,
                "method": res["method"], "step_size": res.get("step_size", np.nan),
                "mean_tree_depth": res.get("mean_tree_depth", np.nan), "divergences": res.get("divergences", np.nan),
                "defects_found": int(Y.sum()), "seconds": round(time.perf_counter() - start, 3), "file": name,
            })
        return name, rows, None
    except Exception as exc:
        return name, [], f"{type(exc).__name__}: {exc}"


# Anchored patterns, so that Office lock files (~$Inspections_...) are not taken for inputs.
MODELS = {
    "zia": {"pattern": re.compile(r"^Inspections_p_(\d+)_scenario_(\d+)\.(xlsx|csv)$"), "prob": "p",
            "xcol": None, "method": "gibbs", "columns": ZIA_COLUMNS, "fit": fit_zia_file, "key_cols": []},
    "bdap": {"pattern": re.compile(r"^Inspections_q_(\d+)_mi_(\d+)_scenario_(\d+)\.(xlsx|csv)$"), "prob": "q",
             "xcol": "max_insp", "xlabel": "Perfect-inspection period $r$", "xsymbol": "$r$", "xname": "r", "sens_x": 6,
             "method": "gibbs", "columns": BDAP_COLUMNS, "fit": fit_bdap_file, "key_cols": []},
    "bdau": {"pattern": re.compile(r"^Inspections_q_(\d+)_scenario_(\d+)\.(xlsx|csv)$"), "prob": "q",
             "xcol": "s", "xlabel": "Number of inspections $s$", "xsymbol": "$s$", "xname": "s", "sens_x": 100,
             "method": "nuts", "columns": BDAU_COLUMNS, "fit": fit_bdau_file, "key_cols": ["s"]},
}


def list_inputs(folder, pattern):
    found = []
    for p in Path(folder).iterdir():
        m = pattern.match(p.name)
        if m:
            found.append((tuple(int(g) for g in m.groups()[:-1]), p))
    return [p for _, p in sorted(found)]


def run_config(model, iterations, burn_in, chains, seed):
    cfg = {"method": MODELS[model]["method"], "iterations": iterations, "burn_in": burn_in, "chains": chains,
           "seed": seed, "strong_center": "mle", "track_length_km": TRACK_LENGTH_KM}
    if model == "bdap":
        cfg |= {"q_update": "full", "include_tail": True}
    if model == "bdau":
        cfg["nuts_backend"] = "numba" if HAVE_NUMBA else "numpy"
    return cfg


# =============================================================================
# Driver
# =============================================================================

def run_study(model, size, prior="baseline", iterations=10_000, burn_in=0.4, chains=2, seed=20261213,
              results_root=RESULTS_ROOT, inputs_root=INPUTS_ROOT, workers=None, limit=None):
    """Fits every input file that has no result yet, then writes the tables and figures."""
    spec = MODELS[model]
    if size not in DATASETS:
        raise ValueError(f"lambda must be one of {list(DATASETS)}")
    if prior not in PRIOR_TYPES:
        raise ValueError(f"prior must be one of {PRIOR_TYPES}")
    folder = Path(inputs_root) / model / f"Inputs_{size}"
    out = Path(results_root) / model / f"Inputs_{size}"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{model}_{prior}"
    csv_path = out / f"{stem}_results.csv"
    cfg = run_config(model, iterations, burn_in, chains, seed)
    cpus = study.available_cpus()
    workers = cpus if workers is None else max(1, workers)

    print(f"{model.upper()} study, lambda = {DATASETS[size]} per day per km ({size}), {prior} prior")
    print(f"Settings: {cfg}")
    if not folder.is_dir():
        raise SystemExit(f"No input folder {folder}. Create the inputs once with "
                         f"python experiments/one_time/make_inputs.py --model {model}")
    files = list_inputs(folder, spec["pattern"])[:limit]
    rows_per_file = len(S_VALUES) if model == "bdau" else 1
    done = study.finished_files(csv_path, ["prior_type", *spec["key_cols"]], rows_per_file)
    todo = [p for p in files if p.name not in done]
    print(f"{folder}: {len(files)} files, {len(files) - len(todo)} already in {csv_path.name}, {len(todo)} to fit",
          flush=True)

    if todo:
        study.check_run_config(out, cfg, name=f"{stem}_run_config.json")
        print(f"CPUs available: {cpus} | workers: {workers}", flush=True)
        if model == "bdau":
            if HAVE_NUMBA:
                fit_bdau(np.array([1, 2, 1]), np.full(3, 5.0), num_iterations=50, seed=0)   # compile once here
                print("NUTS: compiled sampler (numba)", flush=True)
            else:
                print("NUTS: numba is not installed, using the NumPy sampler, which is many times slower.\n"
                      "      Install it with: pip install numba", flush=True)
        start = time.time()
        tasks = [(str(p), size, DATASETS[size], prior, cfg) for p in todo]
        study.run_tasks(tasks, spec["fit"], csv_path, spec["columns"], workers, f"{model} {size} {prior}")
        print(f"Fitting took {(time.time() - start) / 60:.1f} min", flush=True)
    analyze(model, out)


def analyze(model, out):
    """Tables and figures from every <model>_<prior>_results.csv in `out`."""
    spec = MODELS[model]
    prob, xcol = spec["prob"], spec["xcol"]
    parts = {p: out / f"{model}_{p}_results.csv" for p in PRIOR_TYPES}
    parts = {p: f for p, f in parts.items() if f.exists()}
    if not parts:
        print("No results to analyse yet.")
        return
    df = pd.concat([pd.read_csv(f, on_bad_lines="skip") for f in parts.values()], ignore_index=True)
    keys = ["lambda_size", "file", "prior_type", *spec["key_cols"]]
    df = rp.add_metrics(df.drop_duplicates(keys, keep="last"), prob)
    overall, cell, by_x = rp.summary_tables(df, xcol, out, prob=prob)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    written = []
    if model == "zia":
        rp.lines_by_true_value(cell, "p", figures / "metrics_by_p.png")
        written.append("metrics_by_p.png")
    else:
        n = rp.make_heatmaps(cell, xcol, spec["xlabel"], figures / "heatmaps")
        written.append(f"{n} heatmaps")
        if model == "bdap":
            for prior in parts:
                rp.regret_plot(by_x, xcol, spec["xlabel"], spec["xsymbol"], prior,
                               figures / f"regret_q_mae_{prior}.png")
            written.append("regret figures")
        if len(parts) == len(PRIOR_TYPES):
            x = spec["sens_x"]
            n = sum(rp.sensitivity_plot(cell, xcol, x, spec["xsymbol"], q,
                                        figures / f"sensitivity_{spec['xname']}{x}_q{q:g}.png") for q in SENSITIVITY_Q)
            written.append(f"{n} prior-sensitivity figures")
        else:
            missing = [p for p in PRIOR_TYPES if p not in parts]
            written.append(f"prior-sensitivity figures after the {', '.join(missing)} prior(s) are run")
    print(f"\n{len(df)} fits ({', '.join(parts)} prior) in {out}\n")
    rp.print_overall(overall, prob=prob)
    print(f"\nWrote the summary tables to {out} and {'; '.join(written)} to {figures}", flush=True)
