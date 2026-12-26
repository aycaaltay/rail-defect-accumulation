"""
Simulated inspection data in the layout used by the simulation studies.

BDA-P, one file per (q, r, scenario):   Inspections_q_{100*q}_mi_{r}_scenario_{s}.xlsx
BDA-U, one file per (q, scenario):      Inspections_q_{100*q}_scenario_{s}.xlsx
ZIA,   one file per (p, scenario):      Inspections_p_{100*p}_scenario_{s}.xlsx
with columns
    Combination, p, q, Scenario, Inspection, Day, Interval,
    Defects_Accumulated, Defects_Found, W
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .bdap import periodic_perfect

COLUMNS = ["Combination", "p", "q", "Scenario", "Inspection", "Day", "Interval",
           "Defects_Accumulated", "Defects_Found", "W"]


def simulate_inspections(rate_per_day, q, perfect, t, rng):
    """
    rate_per_day : defect arrival rate for the whole segment (lambda * L)
    perfect      : boolean mask of perfect inspections
    t            : interval lengths in days
    Returns (defects present at each inspection, defects found).
    """
    present = 0
    accumulated = np.zeros(len(t), dtype=np.int64)
    found = np.zeros(len(t), dtype=np.int64)
    for i, (ti, perf) in enumerate(zip(t, perfect)):
        present += rng.poisson(rate_per_day * ti)
        accumulated[i] = present
        found[i] = present if perf else rng.binomial(present, q)
        present -= found[i]
    return accumulated, found


def input_file_name(q, r, scenario, ext="xlsx"):
    """r is the perfect-inspection period; r=None gives the BDA-U name (no perfect inspections)."""
    mi = "" if r is None else f"_mi_{int(r)}"
    return f"Inspections_q_{int(round(q * 100))}{mi}_scenario_{int(scenario)}.{ext}"


def _write_inputs(folder, lam, track_length, q_values, r_values, n_scenarios, n_inspections, interval, seed, ext):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    t = np.full(n_inspections, float(interval))
    count = 0
    for qi, q in enumerate(q_values):
        for r in r_values:
            for s in range(n_scenarios):
                rng = np.random.default_rng([*np.atleast_1d(seed), int(round(q * 100)), int(r or 0), s])
                perfect = np.zeros(n_inspections, dtype=bool) if r is None else periodic_perfect(n_inspections, r)
                acc, found = simulate_inspections(lam * track_length, q, perfect, t, rng)
                df = pd.DataFrame({
                    "Combination": qi + 1, "p": 1.0, "q": q, "Scenario": s + 1,
                    "Inspection": np.arange(1, n_inspections + 1),
                    "Day": np.cumsum(t).astype(int), "Interval": interval,
                    "Defects_Accumulated": acc, "Defects_Found": found, "W": np.nan,
                })[COLUMNS]
                path = folder / input_file_name(q, r, s, ext)
                df.to_excel(path, index=False) if ext == "xlsx" else df.to_csv(path, index=False)
                count += 1
    return count


def generate_bdap_inputs(folder, lam, track_length, q_values, r_values, n_scenarios,
                         n_inspections=1000, interval=5, seed=0, ext="xlsx"):
    """Write one seeded BDA-P file per (q, r, scenario). Returns the file count."""
    return _write_inputs(folder, lam, track_length, q_values, r_values, n_scenarios,
                         n_inspections, interval, seed, ext)


def generate_bdau_inputs(folder, lam, track_length, q_values, n_scenarios,
                         n_inspections=1000, interval=5, seed=0, ext="xlsx"):
    """Write one seeded BDA-U file per (q, scenario): no perfect inspections."""
    return _write_inputs(folder, lam, track_length, q_values, [None], n_scenarios,
                         n_inspections, interval, seed, ext)


# =============================================================================
# ZIA: all-or-nothing inspections
# =============================================================================

def simulate_zia_inspections(rate_per_day, p, t, rng):
    """
    Each inspection is zero-inflated with probability p (finds nothing, the
    defects stay on the track) and otherwise finds every defect present.
    Returns (defects present at each inspection, defects found, zero-inflation flag).
    """
    present = 0
    accumulated = np.zeros(len(t), dtype=np.int64)
    found = np.zeros(len(t), dtype=np.int64)
    missed = rng.random(len(t)) < p
    for i, ti in enumerate(t):
        present += rng.poisson(rate_per_day * ti)
        accumulated[i] = present
        if not missed[i]:
            found[i] = present
            present = 0
    return accumulated, found, missed.astype(np.int64)


def zia_file_name(p, scenario, ext="xlsx"):
    return f"Inspections_p_{int(round(p * 100))}_scenario_{int(scenario)}.{ext}"


def generate_zia_inputs(folder, lam, track_length, p_values, n_scenarios,
                        n_inspections=1000, interval_range=(2, 9), seed=0, ext="xlsx"):
    """
    Write one seeded ZIA file per (p, scenario). Intervals are whole days drawn
    uniformly from interval_range (inclusive), as in the paper. Column W holds
    the zero-inflation flag (1 = the inspection missed everything); it is the
    hidden truth, not something a model may use. Returns the file count.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    lo, hi = interval_range
    count = 0
    for pi, p in enumerate(p_values):
        for s in range(n_scenarios):
            rng = np.random.default_rng([*np.atleast_1d(seed), int(round(p * 100)), s])
            t = rng.integers(lo, hi + 1, n_inspections).astype(float)
            acc, found, missed = simulate_zia_inspections(lam * track_length, p, t, rng)
            df = pd.DataFrame({
                "Combination": pi + 1, "p": p, "q": 1.0, "Scenario": s + 1,
                "Inspection": np.arange(1, n_inspections + 1),
                "Day": np.cumsum(t).astype(int), "Interval": t.astype(int),
                "Defects_Accumulated": acc, "Defects_Found": found, "W": missed,
            })[COLUMNS]
            path = folder / zia_file_name(p, s, ext)
            df.to_excel(path, index=False) if ext == "xlsx" else df.to_csv(path, index=False)
            count += 1
    return count
