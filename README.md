# rail-defect-accumulation

Code for "Bayesian Evaluation of Rail-Track Maintenance Policies: Case of Defect
Accumulation" (Altay-Turkoglu, Baykal-Gürsoy, Ruggeri, Soyer), manuscript
JRESS-D-26-04859.

Every table and figure of the real-data analysis and of the simulation studies is
produced by one entry point, `main.py`, with the paper's samplers:
Metropolis-Hastings (Poisson baseline), Gibbs (ZIA, Algorithm 1; BDA-P, Algorithm 2)
and the No-U-Turn Sampler (BDA-U, Algorithm 3). The seed is fixed (20261213).

## Setup

    pip install -r requirements.txt
    pip install numba               # optional: makes NUTS (BDA-U) many times faster
    python -m pytest -q tests

## Real data

    python main.py -r --track 1 --season 1 --model zia
    python main.py -r --track 1 --season 2 --model bdap --prior weak
    python main.py -r --track 2 --model poisson

| Flag | Values | Default |
|---|---|---|
| `-r`, `--real` | fit the real track data | |
| `--track` | `1`, `2` | required |
| `--season` | `1`, `2` (Track 1 only; ignored for Track 2) | required for Track 1 |
| `--model` | `poisson`, `zia`, `bdap` | required |
| `--prior` | `weak`, `baseline`, `strong` | `baseline` |
| `--iterations` | iterations per chain | 10000 |
| `--burn-in` | fraction of each chain discarded | 0.6 |
| `--num-chains` | number of chains | 3 |

Track 1 Season 1 is rows 1-46 of `data/real/Track1.csv` (up to the ultrasound
inspection on day 154, which found nothing), Season 2 is rows 47 to the end, and
Track 2 is all of `data/real/Track2.csv`. Ultrasound inspections are perfect.

Each run writes to `results/real/Track1Season1/`, `Track1Season2/` or `Track2/`:

    <model>_<prior>_results.csv   posterior means, sd and 95% credible intervals of lambda and p or q,
                                  Gelman-Rubin statistics, effective sample sizes, the Beta and Gamma
                                  parameters of the posterior, the maximum-likelihood estimate,
                                  the mean log-likelihood and the log marginal likelihood
    <model>_<prior>_chains.npz    every draw, burn-in included
    <model>_<prior>_trace.png     trace plots and posterior densities
    <model>_<prior>.log           what was printed, with the command and library versions
    summary.csv                   every model and prior run so far for the case (Table 1)

The log marginal likelihood is computed by numerical integration, not from the
draws. Under the strong prior, which is centred on the maximum-likelihood
estimate of the same data, it is not a fair basis for comparing models. The
whole real-data analysis (3 cases x 3 models x 3 priors) takes about a minute.

## Simulation studies

    python main.py --model zia --lambda small
    python main.py --model bdap --lambda large --prior strong

| Flag | Values | Default |
|---|---|---|
| `--model` | `zia`, `bdap`, `bdau` | required |
| `--lambda` | `small` (0.05 per day per km), `large` (5) | required |
| `--prior` | `weak`, `baseline`, `strong` | `baseline` |
| `--iterations` | iterations per chain (NUTS: warm-up included) | 10000 |
| `--burn-in` | fraction of each chain discarded | 0.4 |
| `--num-chains` | number of chains | 2 |

The simulation defaults are the settings of the stored results. One run fits
every input file of the model and lambda setting, 30 scenarios each, on every CPU
available:

- ZIA: every p (0.05 to 0.95);
- BDA-P: every q and every perfect-inspection period r (2-10, 20-100 in steps of 10, 73, 200, 300);
- BDA-U: every q and the first s inspections of each file, s = 2-20, 30-100 in steps of 10.

Results go to `results/<model>/Inputs_<lambda>/`:

    <model>_<prior>_results.csv      one row per fit, appended as fits finish
    <model>_<prior>_run_config.json  the settings of those fits
    <model>_<prior>.log              what was printed
    summary_overall.csv, summary_by_cell.csv, summary_by_max_insp.csv (BDA-P), summary_by_s.csv (BDA-U)
    figures/                         ZIA: error and coverage of lambda and p against the true p
                                     BDA-P, BDA-U: heatmaps/ of the error (MAPE of lambda, MAE of q) and
                                     coverage of lambda and q by (q, r) or (q, s), one per prior;
                                     BDA-P: regret of the q error by r;
                                     prior-sensitivity figures once all three priors are there

A stopped run continues where it stopped, and fits already in the results file
are not repeated. The stored results are complete, so on them `main.py` only
writes the tables and figures. Every fit has its own seed, so the numbers do not
depend on the number of workers. Gibbs fits are reproduced exactly; NUTS fits
can differ in the last digits between machines and library versions.

## Reproducing the paper

The simulated input files (about 26,000 files, 1 GB) are not in git; see
`data/README.md`. With them in `data/simulated/<model>/Inputs_<lambda>/`:

    # real data, every model and prior
    python main.py -r --track 1 --season 1 --model zia        # and so on for each case, model, prior

    # simulation studies, every model, lambda setting and prior
    python main.py --model zia --lambda small --prior weak    # and so on

One-time steps, already done (their outputs are stored):

    python experiments/one_time/make_inputs.py --model zia    # simulated inputs (seeded)
    python experiments/one_time/fig_real_tracks.py            # defects found by each inspection
    python experiments/one_time/online_real.py                # online analysis of Track 1
    python experiments/one_time/fig_bdau_sampler_traces.py    # standard Gibbs sampler next to NUTS
    python experiments/one_time/split_stored_results.py       # stored results -> results/<model>/Inputs_<lambda>/

## Layout

    main.py                       the entry point
    src/railbayes/                models and shared code
        zia.py, bdap.py, bdau.py  the three models: likelihoods, samplers, exact posteriors
        poisson.py                baseline Poisson model: Metropolis-Hastings and the exact Gamma posterior
        _nuts_compiled.py         NUTS compiled with numba (used when numba is installed)
        bdau_naive_gibbs.py       the standard Gibbs sampler that fails on BDA-U (for reference only)
        real_mcmc.py              real-data fits behind main.py -r
        sim_study.py              simulation studies behind main.py
        realdata.py               reading the track files, seasons
        compare.py                log-likelihoods and marginal likelihoods for comparing models
        priors.py                 weak, baseline and strong priors
        diagnostics.py            Gelman-Rubin statistic, effective sample size
        simulate.py               seeded generator of inspection files
        study.py                  worker pool, restart support, settings guard
        reporting.py              summary tables and figures
        runlog.py                 log files
    experiments/
        one_time/                 scripts run once; their outputs are stored
        legacy/                   the original runners and analyses (exact method by default) and
                                  run_all.sh, which produced the stored simulation results; kept for
                                  comparison, not rerun; they write to results/archive/
    tests/
    data/
        real/                     track inspection data
        simulated/<model>/        simulated inputs (not in git)
    results/
        real/<case>/              real-data results
        real/figures/             the data figures
        real/online/              online analysis
        <model>/Inputs_<lambda>/  simulation results
        bdau/figures/             sampler comparison figure
        archive/                  earlier results: exact method (*_exact), the original sampler
                                  runs (zia_gibbs, bdap_gibbs, bdau_nuts), earlier real-data figures
    docs/                         figure sources

The exact-method code stays in `src/railbayes` for comparison and for the tests,
which check every sampler against it; `main.py` never uses it for estimation.

## License

MIT, see `LICENSE`.
