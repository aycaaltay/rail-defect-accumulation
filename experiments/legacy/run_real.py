#!/usr/bin/env python3
"""
LEGACY (kept for comparison, not rerun). Original real-data fits with the exact method. The paper's results come from
main.py; see the README. Defaults point at results/archive/ so that nothing new is overwritten.

Fit the Poisson baseline, ZIA, BDA-P and BDA-U to the real track data.

    python experiments/legacy/run_real.py

Reads every csv in data/real (columns Type, Interval, Defects, Length; rows in
inspection order) and writes results/real/real_results.csv, one row per case,
model and prior. Track1 is fitted as two seasons and also as a whole. All fits
draw independently from the exact posterior.

Type 2 inspections are perfect. BDA-P and ZIA use that; BDA-U has no perfect
inspections by definition and treats every row as imperfect; the Poisson
baseline treats every row as perfect.

Columns
    miss_or_find   posterior mean of p for ZIA (chance that an inspection misses
                   everything) and of q for BDA-P, BDA-U (chance of finding each defect)
    mean_loglik    log-likelihood of the observed defects, averaged over the posterior
    log_evidence   log marginal likelihood; left empty for the strong prior, which
                   is centred on the data
"""

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from railbayes.bdap import fit_bdap  # noqa: E402
from railbayes.compare import log_evidence, loglik_bdap, loglik_poisson, loglik_zia  # noqa: E402
from railbayes.priors import PRIOR_TYPES, prior_params  # noqa: E402
from railbayes.zia import fit_zia, p_mle  # noqa: E402

MODELS = ["poisson", "zia", "bdap", "bdau"]

# Season 1 ends with this inspection (row number, from 1): the ultrasound
# inspection on day 154, which found nothing. It is perfect, so Season 2 starts
# from a track without defects and the seasons can be fitted separately.
SEASON_1_ENDS = {"Track1": 46}


def read_track(path):
    df = pd.read_csv(path)
    if df["Length"].nunique() != 1:
        raise ValueError(f"{path.name}: more than one track length")
    if not df["Type"].isin([1, 2]).all():
        raise ValueError(f"{path.name}: Type must be 1 or 2")
    return (df["Defects"].to_numpy(), df["Interval"].to_numpy(dtype=float),
            (df["Type"] == 2).to_numpy(), float(df["Length"].iloc[0]))


def cases(name, Y, t, perfect):
    """(case name, Y, t, perfect) for each season, then for the whole track."""
    cut = SEASON_1_ENDS.get(name)
    if cut:
        if not (perfect[cut - 1] and Y[cut - 1] == 0 and perfect[cut] and Y[cut] == 7):
            raise ValueError(f"{name}: row {cut} is not the day-154 ultrasound inspection; check SEASON_1_ENDS")
        yield f"{name} season 1", Y[:cut], t[:cut], perfect[:cut]
        yield f"{name} season 2", Y[cut:], t[cut:], perfect[cut:]
    yield name, Y, t, perfect


def fit(model, prior, Y, t, perfect, length, seed):
    mask = np.zeros(len(Y), dtype=bool) if model == "bdau" else perfect
    prob_mle = (lambda: p_mle(Y, t, length, perfect=mask)) if model == "zia" else None
    a, b, v1, v2 = prior_params(prior, Y, t, mask, length, prob_mle=prob_mle)
    if model == "poisson":
        lam = np.random.default_rng(seed).gamma(a + Y.sum(), 1 / (b + length * t.sum()), 12_000)
        x, ll = None, loglik_poisson(Y, t, lam, length)
    elif model == "zia":
        res = fit_zia(Y, t, alpha=a, beta=b, u1=v1, u2=v2, track_length=length, seed=seed, perfect=mask)
        lam, x = res["chains_lambda"].ravel(), res["chains_p"].ravel()
        ll = loglik_zia(Y, t, mask, lam, x, length)
    else:
        res = fit_bdap(Y, t, mask, alpha=a, beta=b, v1=v1, v2=v2, track_length=length, method="exact", seed=seed)
        lam, x = res["chains_lambda"].ravel(), res["chains_q"].ravel()
        ll = loglik_bdap(Y, t, mask, lam, x, length)

    row = {"model": model, "prior_type": prior, "lambda_est": lam.mean(),
           "lambda_ci_lower": np.percentile(lam, 2.5), "lambda_ci_upper": np.percentile(lam, 97.5)}
    if x is not None:
        nu = x.mean() * (1 - x.mean()) / x.var() - 1         # Beta with the same mean and variance
        row |= {"miss_or_find": x.mean(), "mf_ci_lower": np.percentile(x, 2.5), "mf_ci_upper": np.percentile(x, 97.5),
                "post_beta_1": x.mean() * nu, "post_beta_2": (1 - x.mean()) * nu}
    row |= {"post_alpha": a + Y.sum(), "post_beta": (a + Y.sum()) / lam.mean(), "mean_loglik": ll.mean()}
    if prior != "strong":
        row["log_evidence"] = log_evidence("bdap" if model == "bdau" else model, Y, t, mask, a, b, v1, v2, length)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(REPO / "data" / "real"))
    ap.add_argument("--results", default=str(REPO / "results" / "archive" / "real_exact"))
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    rows = []
    for path in sorted(Path(args.data).glob("*.csv")):
        *data, length = read_track(path)
        for case, Y, t, perfect in cases(path.stem, *data):
            print(f"{case}: {len(Y)} inspections ({perfect.sum()} perfect), {Y.sum()} defects, "
                  f"{t.sum():g} days, {length} km")
            for model in MODELS:
                for prior in PRIOR_TYPES:
                    seed = np.random.SeedSequence([args.seed, *(zlib.crc32(s.encode()) for s in (case, model, prior))])
                    rows.append({"case": case, **fit(model, prior, Y, t, perfect, length, seed),
                                 "n_inspections": len(Y), "n_perfect": int(perfect.sum()),
                                 "defects": int(Y.sum()), "days": t.sum(), "length_km": length})
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "real_results.csv", index=False)
    show = ["case", "model", "prior_type", "lambda_est", "lambda_ci_lower", "lambda_ci_upper",
            "miss_or_find", "mf_ci_lower", "mf_ci_upper", "mean_loglik", "log_evidence"]
    print(df[show].to_string(index=False, float_format="%.4f", na_rep="-"))
    print(f"\n{len(df)} rows in {out / 'real_results.csv'}")


if __name__ == "__main__":
    main()
