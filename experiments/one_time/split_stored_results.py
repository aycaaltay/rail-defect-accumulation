#!/usr/bin/env python3
"""
Copy the stored simulation results of the paper's samplers into the layout of main.py.

    python experiments/one_time/split_stored_results.py

The studies were run once with the original runners (experiments/legacy/run_all.sh,
archive results_20261214_034945.tar.gz): Gibbs for ZIA and BDA-P, NUTS for BDA-U,
10,000 iterations, 2 chains, 40% burn-in, seed 20261213. Their results are in
results/archive/<model>_gibbs and results/archive/bdau_nuts, one file per lambda
setting with all three priors. This script writes each (lambda, prior) part to
results/<model>/Inputs_<lambda>/<model>_<prior>_results.csv together with the run
settings, so that main.py treats those fits as done and only draws the tables and
figures. Existing files are not overwritten.
"""

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from railbayes.priors import PRIOR_TYPES  # noqa: E402
from railbayes.sim_study import MODELS, RESULTS_ROOT, run_config  # noqa: E402

SOURCES = {"zia": "zia_gibbs", "bdap": "bdap_gibbs", "bdau": "bdau_nuts"}
STORED = {"iterations": 10_000, "burn_in": 0.4, "chains": 2, "seed": 20261213}


def main():
    for model, source in SOURCES.items():
        for size in ("small", "large"):
            src = RESULTS_ROOT / "archive" / source / f"{model}_results_{size}.csv"
            if not src.exists():
                print(f"{src}: not found, skipped")
                continue
            df = pd.read_csv(src)
            out = RESULTS_ROOT / model / f"Inputs_{size}"
            out.mkdir(parents=True, exist_ok=True)
            for prior in PRIOR_TYPES:
                part = df[df["prior_type"] == prior][MODELS[model]["columns"]]
                dest = out / f"{model}_{prior}_results.csv"
                if dest.exists():
                    print(f"{dest}: exists, left as it is")
                    continue
                part.to_csv(dest, index=False)
                cfg = run_config(model, **STORED)
                if model == "bdau":
                    cfg["nuts_backend"] = "numba"                # as recorded in the stored run
                cfg["copied_from"] = str(src.relative_to(REPO)).replace("\\", "/")
                (out / f"{model}_{prior}_run_config.json").write_text(json.dumps(cfg, indent=2))
                print(f"{dest.relative_to(REPO)}: {len(part)} fits")


if __name__ == "__main__":
    main()
