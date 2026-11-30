# Project facts (descriptive, after the one-time test)

`scripts/54_project_facts.py --final-test`, 26.11.2026. Descriptive only: nothing here is tuned or fed back (decision 98). Detector v1 cache, confidence ≥ 0.559 (frozen operating point), on board = mask centroid in ROI v1, every 30th frame. Crowding in bee lengths (1 bee = 40 px in 2123, 60 px in 2125).

## 1. How 2123 and 2125 differ

| | 2123 | 2125 |
|---|---|---|
| video (min, sampled) | 37.54 | 10.34 |
| bees on the board per frame, median [p10, p90] | 89 [79, 97] | 37 [30, 46] |
| board covered by bee masks, median (p90) | 0.28 (0.30) | 0.16 (0.19) |
| bees with ≥ 2 neighbours within one bee length (crowd rule), median share | 0.76 | 0.54 |
| nearest neighbour, median (bee lengths) | 0.68 | 0.76 |
| mask area, median (px) | 652 | 1510 (length ratio 1.52) |
| predicted arrivals > 0.25 s per min | 171.4 | 89.0 |
| predicted 'into the hive' per min | 193.2 | 46.7 |
| predicted 'out of the hive' per min | 125.4 | 27.4 |
| arrivals whose end is censored | 0.54 | 0.78 |
| labelled bees per frame, median | 73 | 30 |
| crowd regions per labelled frame, mean | 5.0 | 2.4 |

Traffic numbers are predicted and fragment-inflated (a broken track starts a new stay): compare them between recordings only as a trend.

2123 by light phase: even: 91 bees, coverage 0.28, crowd share 0.78; no labelled frame: 89 bees, coverage 0.28, crowd share 0.77; sunny: 84 bees, coverage 0.27, crowd share 0.71

## 2. Crowding vs. accuracy

**Level 1 (per labelled frame, F1 at the frozen operating point; Spearman ρ, p):**

| frames | n | F1 median | F1 min | ρ bees vs F1 | ρ crowd area vs F1 |
|---|---|---|---|---|---|
| test 2123 | 20 | 0.969 | 0.918 | 0.12 (0.605) | 0.32 (0.163) |
| test 2125 | 20 | 0.94 | 0.848 | 0.05 (0.835) | 0.08 (0.752) |
| val 2123 | 12 | 0.962 | 0.878 | -0.09 (0.795) | 0.42 (0.181) |

2123 val + test pooled (32 frames): ρ 0.08 (p 0.686); F1 median 0.964 in frames with ≤ 64 bees vs 0.969 above.

**Level 3 (per scored clip):**

| clip | bees on board | coverage | crowd share | hand stays / min | starts unknown | mostly tracked | lingering F1 | share error | start / end error (s) |
|---|---|---|---|---|---|---|---|---|---|
| V1 | 88 | 0.288 | 0.749 | 334.0 | 0.67 | 0.437 | 0.72 | -0.06 | 0.92 / 0.8 |
| T1 | 95 | 0.295 | 0.786 | 288.0 | 0.7 | 0.295 | 0.581 | -0.23 | 1.5 / 1.29 |
| T3 | 43 | 0.186 | 0.585 | 159.0 | 0.62 | 0.365 | 0.649 | +0.14 | 0.42 / 0.52 |

Three clips are three points: a pattern, not a correlation. Within V1, the per-bee picture is in `docs/results/tracking_failures.md` (mostly tracked 0.62 / 0.38 / 0.17 for bees occluded < 5 % / 5–25 % / ≥ 25 % of their frames).

## 3. Hand labels

Masks: 92 frames, 5851 bees, 408 crowd regions, 32 bees flagged flying, 55 unsure. test: 40 frames, 1945 bees; train: 40 frames, 3154 bees; val: 12 frames, 752 bees.

| stay clip | bees followed | bee-minutes | waypoints | clicking minutes | clip seconds |
|---|---|---|---|---|---|
| TR01 | 87 | 12.4 | 4409 | 21.8 | 10.0 |
| TR02 | 76 | 10.7 | 3802 | 17.5 | 10.0 |
| TR03 | 92 | 13.0 | 4630 | 23.9 | 10.0 |
| V1 | 170 | 74.0 | 26159 | 151.0 | 90.1 |
| T1 | 289 | 99.5 | 35725 | 208.3 | 60.1 |
| T3 | 159 | 43.6 | 15755 | 103.6 | 60.1 |
| **total** | 873 | 253.2 | 90480 | 526.1 | |

## 4. Split leak (bees seen in two splits)

At the 32 labelled val/test frames of 2123, 2903 predicted stays are on the board; 103 of them (3.5%) started in a block of another split, 316 in the buffer sequence. Predicted stays are fragmented, so this is a lower bound.
