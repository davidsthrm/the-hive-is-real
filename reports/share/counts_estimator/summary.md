# Share without tracking (B3) and Peterson bounds (B4) – decision 108

`scripts/55_share_from_counts.py`; non-test 2123 runs (65 sequences, 32.5 min) and V1 (val). Counts: detector v1, confidence ≥ 0.559, centroid in ROI v1, every 3rd frame; autocovariance fitted on lags 0.5–240 s.

## B3: share from the count autocorrelation (M/G/∞)

| | fast mean (s) | slow mean (s) | weight in counts fast / slow | share of arrivals fast / slow | **S(12)** |
|---|---|---|---|---|---|
| pooled | 1.4 | 32 | 0.23 / 0.77 | 0.87 / 0.13 | **0.09** |
| run 15–29 | 4.6 | 10 | 0.92 / 0.08 | 0.96 / 0.04 | 0.08 |
| run 35–66 | 1.3 | 43 | 0.22 / 0.78 | 0.90 / 0.10 | 0.07 |
| run 72–89 | 0.3 | 29 | 0.20 / 0.80 | 0.96 / 0.04 | 0.03 |

Check against the remaining stay measured by hand (bees present at a moment, Kaplan–Meier, 95 % bootstrap):

| quantity | by hand [95 %] | from the counts | inside |
|---|---|---|---|
| TR R(5) | 0.96 [0.93, 0.98] | 0.67 | no |
| TR R(10) | 0.89 [0.84, 0.93] | 0.56 | no |
| V1 R(10) | 0.91 [0.85, 0.97] | 0.56 | no |
| V1 R(30) | 0.72 [0.61, 0.83] | 0.30 | no |

**Rule of decision 108: not adopted.**

For comparison: tracked two-process fit (decision 88) fast 3.2 s / slow 98 s, weights 0.55 / 0.45, share of arrivals > 12 s 0.42; hand truth on the clips V1 0.63, T1 0.70 (2123).

## B4: Peterson bounds on the tracked share (arrivals > 0.25 s, τ 12 s)

| data | arrivals | Kaplan–Meier (headline) | lower bound (censored = left) | upper bound (censored or 'into the hive' = stayed) | censored | 'into the hive' ends |
|---|---|---|---|---|---|---|
| non-test 2123 | 5452 | 0.42 | 0.16 | 0.97 | 0.54 | 0.43 |
| V1 (val), hand truth 0.63 | 82 | 0.58 | 0.28 | 0.99 | 0.63 | 0.35 |

Limits: B3 assumes stationary, random arrivals and stays that do not depend on crowding; traffic trends add slow covariance. B4's band is wide by construction: it says how much the share could move if every uncertain end were the opposite of what the pipeline assumes.
