"""main.py: flag checks, the real-data runner and the simulation file listing."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from railbayes import study  # noqa: E402
from railbayes.real_mcmc import fit_case, fit_data  # noqa: E402
from railbayes.realdata import load_case  # noqa: E402
from railbayes.sim_study import MODELS, list_inputs  # noqa: E402
from railbayes.zia import exact_posterior  # noqa: E402

spec = importlib.util.spec_from_file_location("main", REPO / "main.py")
main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(main)


def test_real_defaults():
    a = main.parse_args(["-r", "--track", "1", "--season", "2", "--model", "zia"])
    assert (a.prior, a.iterations, a.burn_in, a.num_chains) == ("baseline", 10_000, 0.6, 3)


def test_simulation_defaults_match_the_stored_runs():
    a = main.parse_args(["--model", "bdau", "--lambda", "large"])
    assert (a.prior, a.iterations, a.burn_in, a.num_chains) == ("baseline", 10_000, 0.4, 2)


@pytest.mark.parametrize("argv", [
    ["-r", "--model", "zia"],                                      # no track
    ["-r", "--track", "1", "--model", "zia"],                      # Track 1 without a season
    ["-r", "--track", "2", "--model", "bdau"],                     # no BDA-U for real data
    ["-r", "--track", "2", "--model", "zia", "--lambda", "small"],
    ["--model", "zia"],                                            # simulations need --lambda
    ["--model", "poisson", "--lambda", "small"],                   # no Poisson simulation study
    ["--model", "zia", "--lambda", "small", "--track", "1"],
    ["--model", "zia", "--lambda", "small", "--burn-in", "1"],
])
def test_bad_combinations_are_refused(argv):
    with pytest.raises(SystemExit):
        main.parse_args(argv)


def test_track_2_ignores_season():
    a = main.parse_args(["-r", "--track", "2", "--season", "1", "--model", "poisson"])
    assert a.track == 2


def test_seasons_split_track_1():
    s1, s2 = load_case(1, 1), load_case(1, 2)
    assert s1["rows"] == (1, 46) and s2["rows"][0] == 47
    assert s1["perfect"][-1] and s1["Y"][-1] == 0
    assert load_case(2)["label"] == "Track2"


def test_zia_gibbs_agrees_with_exact_posterior_on_track_2():
    case = load_case(2)
    row = fit_data(case["Y"], case["t"], case["perfect"], case["length"], "zia", iterations=4000, chains=2, seed=1)[0]
    exact = exact_posterior(case["Y"], case["t"], track_length=case["length"], perfect=case["perfect"])
    assert row["prob_mean"] == pytest.approx(exact["p_mean"], abs=0.02)
    assert row["lambda_mean"] == pytest.approx(exact["lambda_mean"], rel=0.03)


def test_fit_case_writes_its_files(tmp_path):
    row = fit_case(1, 2, "bdap", "baseline", iterations=600, burn_in=0.5, chains=2, results_root=tmp_path)
    out = tmp_path / "Track1Season2"
    for name in ("bdap_baseline_results.csv", "bdap_baseline_chains.npz", "bdap_baseline_trace.png", "summary.csv"):
        assert (out / name).exists()
    draws = np.load(out / "bdap_baseline_chains.npz")
    assert draws["lambda_draws"].shape == (2, 600) and int(draws["burn_in_iterations"]) == 300
    assert pd.read_csv(out / "summary.csv")["model"].tolist() == ["bdap"]
    assert np.isfinite(row["log_evidence"]) and 0 < row["prob_mle"] < 1


def test_inputs_ignore_office_lock_files(tmp_path):
    for name in ("Inspections_q_50_mi_6_scenario_0.xlsx", "~$Inspections_q_50_mi_6_scenario_1.xlsx",
                 "Inspections_q_50_mi_6_scenario_2.xlsx"):
        (tmp_path / name).touch()
    files = list_inputs(tmp_path, MODELS["bdap"]["pattern"])
    assert [f.name for f in files] == ["Inspections_q_50_mi_6_scenario_0.xlsx", "Inspections_q_50_mi_6_scenario_2.xlsx"]


def test_settings_guard(tmp_path):
    study.check_run_config(tmp_path, {"chains": 2}, name="x_run_config.json")
    assert json.loads((tmp_path / "x_run_config.json").read_text()) == {"chains": 2}
    study.check_run_config(tmp_path, {"chains": 2}, name="x_run_config.json")
    with pytest.raises(SystemExit):
        study.check_run_config(tmp_path, {"chains": 3}, name="x_run_config.json")
