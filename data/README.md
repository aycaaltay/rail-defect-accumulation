# Data

Each model has its own simulated inputs, because the inspection mechanism differs.

    data/simulated/bdap/Inputs_small/    lambda = 0.05 per day per km
    data/simulated/bdap/Inputs_large/    lambda = 5 per day per km
    data/simulated/bdau/                 same two folders, BDA-U inputs
    data/simulated/zia/                  same two folders, ZIA inputs
    data/real/                           track inspection data

The simulated input folders are not stored in git (thousands of files each).
`python experiments/one_time/make_inputs.py --model <model>` writes them from a
fixed seed. For ZIA it reproduces the stored files exactly. The stored BDA-P and
BDA-U files, which the stored results were fitted to, were made by an earlier
generator and differ from what this script writes.

## Simulated inspection files

BDA-P has one file per (q, r, scenario), named `Inspections_q_<100q>_mi_<r>_scenario_<s>.xlsx`.
BDA-U has one file per (q, scenario), named `Inspections_q_<100q>_scenario_<s>.xlsx`; the
study uses the first s inspections of each file.

| Column | Meaning |
|---|---|
| Combination | index of the parameter combination |
| p | zero-inflation parameter (ZIA only) |
| q | true detection probability |
| Scenario | replicate number |
| Inspection | inspection index, starting at 1 |
| Day | day of the inspection |
| Interval | days since the previous inspection |
| Defects_Accumulated | defects on the track at the inspection |
| Defects_Found | defects detected (the only observed count) |
| W | inspection type flag (unused for BDA-P) |

ZIA has one file per (p, scenario), named `Inspections_p_<100p>_scenario_<s>.xlsx`. Each
inspection misses everything with probability `p` and otherwise finds every defect present;
`W` is 1 for the inspections that missed (the hidden truth), and intervals vary from 2 to 9 days.

For BDA-P, every `r`-th inspection (Inspection divisible by `mi`) is perfect.
The segment is 10 km long, so counts arrive at rate 10 * lambda per day.

## Real track data

`real/Track1.csv` (24.403 km) and `real/Track2.csv` (12.966 km), one row per
inspection, ordered by the day the inspection finished.

| Column | Meaning |
|---|---|
| index | inspection number |
| Type | 1 = walking inspection, 2 = ultrasound inspection (treated as perfect) |
| Interval | days from the previous inspection's finish to this one's (from day 0 for the first) |
| Defects | defects found |
| Length | track length in km |

In Track 1 a walking and an ultrasound inspection both finished on day 299. The
models need a positive interval, so the walking inspection is placed on day 298.
