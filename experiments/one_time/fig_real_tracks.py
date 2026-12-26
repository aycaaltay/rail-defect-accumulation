#!/usr/bin/env python3
"""
Defects found by each inspection on the real tracks, against the finishing day.

    python experiments/one_time/fig_real_tracks.py

Writes results/real/figures/Track_1.png and Track_2.png. The dotted line on
Track 1 separates the two seasons. Run once: the data do not change.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from railbayes.realdata import SEASON_1_ENDS, read_track  # noqa: E402


def draw(name, path):
    Y, t, perfect, _ = read_track(REPO / "data" / "real" / f"{name}.csv")
    day = np.cumsum(t)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(day[~perfect], Y[~perfect], s=36, color="steelblue", label="Walking inspection", zorder=2)
    ax.scatter(day[perfect], Y[perfect], s=36, color="firebrick", label="Ultrasound inspection", zorder=3)
    cut = SEASON_1_ENDS.get(name)
    if cut:                                                  # between the last day of Season 1 and the first of Season 2
        ax.plot([(day[cut - 1] + day[cut]) / 2] * 2, [0, Y.max() + 1], color="red", linestyle=":", zorder=1)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Number of defects found")
    ax.legend(loc="upper left", markerscale=0.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{path}: {len(Y)} inspections, {Y.sum()} defects")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "results" / "real" / "figures"))
    args = ap.parse_args()
    draw("Track1", Path(args.out) / "Track_1.png")
    draw("Track2", Path(args.out) / "Track_2.png")


if __name__ == "__main__":
    main()
