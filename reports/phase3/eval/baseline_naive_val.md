# Level-1 mask scores - baseline_naive_val on val

Written by `scripts/22_eval_masks.py` on 10.11.2026. Predictions: `data/predictions/baseline_naive_val.json` ({"model": "baseline_naive", "variant": "naive", "script": "scripts/23_baseline.py", "params": {"yellow": 2.5, "thr": 16, "hole": 150, "area_min": 200, "area_bee": 600, "split_from": 1.7, "peak_window": 19, "peak_min": 4, "sigma": 1.5, "area_spread": 0.5, "naive_thr": 25}, "background_frames": 60}). Labels: `data/converted/v1.1_round1_reviewed/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.15764122025981608 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 27 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.010 [0.006, 0.015] | 0.002 [0.001, 0.003] |
| 2123 even | 6 (3) | 391 | 0.016 [0.013, 0.027] | 0.003 [0.002, 0.005] |
| 2123 sunny | 6 (3) | 349 | 0.005 [0.003, 0.013] | 0.001 [0.001, 0.002] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.166 [0.136, 0.197] | 0.034 [0.028, 0.040] | 0.056 [0.047, 0.067] | 25 / 126 / 715 | 0.58 (0.51) |
| 2123 even | 0.224 [0.184, 0.265] | 0.038 [0.031, 0.046] | 0.066 [0.054, 0.078] | 15 / 52 / 376 | 0.56 (0.50) |
| 2123 sunny | 0.119 [0.080, 0.163] | 0.029 [0.020, 0.040] | 0.046 [0.031, 0.064] | 10 / 74 / 339 | 0.61 (0.54) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -50.5 [-54.0, -47.5] | 50.5 [47.5, 54.0] | 63 |
| 2123 even | 64 | -54.0 [-61.0, -50.5] | 54.0 [50.5, 61.0] | 63 |
| 2123 sunny | 57 | -44.5 [-51.5, -39.0] | 44.5 [39.0, 51.5] | 54 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.008, 0.012] | [0.047, 0.064] |
| 2123 even | 3 | [0.016, 0.027] | [0.052, 0.074] |
| 2123 sunny | 3 | [0.003, 0.009] | [0.031, 0.062] |
