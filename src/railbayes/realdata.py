"""
The real track data: reading the files and selecting a case (track and season).

data/real/Track<n>.csv has the columns Type, Interval, Defects, Length, one row
per inspection in inspection order. Type 2 inspections (ultrasound) are perfect.
"""

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
REAL_DIR = REPO / "data" / "real"

# Season 1 of Track 1 ends with this inspection (row number, from 1): the
# ultrasound inspection on day 154, which found nothing. It is perfect, so
# Season 2 starts from a track without defects and the seasons can be fitted
# separately.
SEASON_1_ENDS = {"Track1": 46}


def read_track(path):
    """(Y, t, perfect, length) from one track file."""
    df = pd.read_csv(path)
    if df["Length"].nunique() != 1:
        raise ValueError(f"{Path(path).name}: more than one track length")
    if not df["Type"].isin([1, 2]).all():
        raise ValueError(f"{Path(path).name}: Type must be 1 or 2")
    return (df["Defects"].to_numpy(), df["Interval"].to_numpy(dtype=float),
            (df["Type"] == 2).to_numpy(), float(df["Length"].iloc[0]))


def check_season_split(name, Y, perfect):
    cut = SEASON_1_ENDS[name]
    if not (perfect[cut - 1] and Y[cut - 1] == 0 and perfect[cut] and Y[cut] == 7):
        raise ValueError(f"{name}: row {cut} is not the day-154 ultrasound inspection; check SEASON_1_ENDS")
    return cut


def load_case(track, season=None, data_dir=REAL_DIR):
    """
    One real-data case.

    track   1 or 2
    season  1 or 2 for Track 1 (required); ignored for Track 2

    Returns a dict with the case label ("Track1Season1", "Track1Season2" or
    "Track2", also the name of its results folder), Y, t, perfect, length and
    the rows of the track file used (from 1).
    """
    name = f"Track{int(track)}"
    Y, t, perfect, length = read_track(Path(data_dir) / f"{name}.csv")
    rows = np.arange(1, len(Y) + 1)
    if name in SEASON_1_ENDS:
        if season not in (1, 2):
            raise ValueError(f"{name} needs season 1 or 2")
        cut = check_season_split(name, Y, perfect)
        part = slice(0, cut) if season == 1 else slice(cut, None)
        Y, t, perfect, rows = Y[part], t[part], perfect[part], rows[part]
        label = f"{name}Season{season}"
    else:
        label = name
    return {"label": label, "Y": Y, "t": t, "perfect": perfect, "length": length,
            "rows": (int(rows[0]), int(rows[-1]))}
