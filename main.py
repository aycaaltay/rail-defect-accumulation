#!/usr/bin/env python3
"""
Fit the models of the paper to the real tracks or run a simulation study.

Real data (-r):
    python main.py -r --track 1 --season 1 --model zia
    python main.py -r --track 2 --model bdap --prior strong

    --track 1|2, --season 1|2 (Track 1 only), --model poisson|zia|bdap
    Results, draws, trace plots and the log go to results/real/<Track1Season1|Track1Season2|Track2>/,
    in files named <model>_<prior>_*; summary.csv there collects every model and prior run so far.

Simulation studies (no -r):
    python main.py --model zia --lambda small
    python main.py --model bdau --lambda large --prior weak

    --model zia|bdap|bdau, --lambda small|large (0.05 or 5 per day per km)
    Every input file of the model and lambda setting is fitted: all p (ZIA), all q and r (BDA-P),
    all q and s (BDA-U), 30 scenarios each, on every CPU available. Results, tables, figures and the
    log go to results/<model>/Inputs_<lambda>/. Fits already in the results file are not repeated,
    so the stored results are only summarised and plotted again.

Samplers: Metropolis-Hastings (Poisson), Gibbs (ZIA, Algorithm 1; BDA-P, Algorithm 2),
No-U-Turn Sampler (BDA-U, Algorithm 3). The seed is 20261213 and the strong prior is centred
on the maximum-likelihood estimate.
"""

import os

# One thread per process: the simulation studies get their parallelism from the worker pool.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))

SEED = 20261213
REAL_MODELS = ["poisson", "zia", "bdap"]
SIM_MODELS = ["zia", "bdap", "bdau"]
PRIORS = ["weak", "baseline", "strong"]
DEFAULTS = {True: {"burn_in": 0.6, "num_chains": 3},       # real data
            False: {"burn_in": 0.4, "num_chains": 2}}      # simulations: the settings of the stored results


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-r", "--real", action="store_true", help="fit the real track data (default: simulation study)")
    ap.add_argument("--track", type=int, choices=[1, 2], help="real data: track (required with -r)")
    ap.add_argument("--season", type=int, choices=[1, 2], help="real data: season of Track 1 (required for Track 1)")
    ap.add_argument("--model", required=True, choices=sorted(set(REAL_MODELS + SIM_MODELS)),
                    help="real data: poisson, zia or bdap; simulations: zia, bdap or bdau")
    ap.add_argument("--lambda", dest="lam", choices=["small", "large"],
                    help="simulations: lambda setting, small = 0.05, large = 5 per day per km (required without -r)")
    ap.add_argument("--prior", default="baseline", choices=PRIORS, help="prior setting (default: baseline)")
    ap.add_argument("--iterations", type=int, default=10_000, help="iterations per chain (default: 10000)")
    ap.add_argument("--burn-in", type=float, default=None,
                    help="fraction of each chain discarded (default: 0.6 for real data, 0.4 for simulations)")
    ap.add_argument("--num-chains", type=int, default=None,
                    help="number of chains (default: 3 for real data, 2 for simulations)")
    args = ap.parse_args(argv)

    if args.real:
        if args.lam is not None:
            ap.error("--lambda is for simulations; leave it out with -r")
        if args.track is None:
            ap.error("-r needs --track 1 or 2")
        if args.track == 1 and args.season is None:
            ap.error("Track 1 needs --season 1 or 2")
        if args.model not in REAL_MODELS:
            ap.error(f"with -r, --model must be one of {', '.join(REAL_MODELS)} "
                     "(the ultrasound inspections are perfect, so there is no BDA-U fit)")
    else:
        if args.track is not None or args.season is not None:
            ap.error("--track and --season are for real data; add -r")
        if args.lam is None:
            ap.error("simulations need --lambda small or large")
        if args.model not in SIM_MODELS:
            ap.error(f"without -r, --model must be one of {', '.join(SIM_MODELS)}")
    for key, value in DEFAULTS[args.real].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.iterations < 1:
        ap.error("--iterations must be at least 1")
    if not 0 <= args.burn_in < 1:
        ap.error("--burn-in is a fraction: at least 0 and below 1")
    if args.num_chains < 1:
        ap.error("--num-chains must be at least 1")
    return args


def versions():
    """Interpreter and library versions, for the log (NUTS draws can differ slightly between versions)."""
    import platform
    import numpy
    out = f"Python {platform.python_version()} on {platform.system()}, numpy {numpy.__version__}"
    try:
        import numba
        out += f", numba {numba.__version__}"
    except ImportError:
        out += ", numba not installed"
    return out


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):                  # the tables print λ; Windows consoles default to cp1252
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = parse_args(argv)
    from railbayes.runlog import tee_log
    command = "python main.py " + " ".join(sys.argv[1:] if argv is None else argv)

    if args.real:
        from railbayes.real_mcmc import RESULTS_ROOT, fit_case
        season = args.season if args.track == 1 else None
        label = f"Track1Season{season}" if args.track == 1 else "Track2"
        with tee_log(RESULTS_ROOT / label / f"{args.model}_{args.prior}.log", command):
            print(versions())
            if args.track == 2 and args.season is not None:
                print("Track 2 has no seasons: --season is ignored.")
            if args.num_chains == 1:
                print("With one chain the Gelman-Rubin statistic cannot be computed.")
            fit_case(args.track, season, args.model, args.prior, args.iterations, args.burn_in,
                     args.num_chains, SEED)
    else:
        from railbayes.sim_study import RESULTS_ROOT, run_study
        out = RESULTS_ROOT / args.model / f"Inputs_{args.lam}"
        with tee_log(out / f"{args.model}_{args.prior}.log", command):
            print(versions())
            run_study(args.model, args.lam, args.prior, args.iterations, args.burn_in, args.num_chains, SEED)


if __name__ == "__main__":
    main()
