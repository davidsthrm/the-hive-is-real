# Level-1 mask scores - baseline_val on val

Written by `scripts/22_eval_masks.py` on 10.11.2026. Predictions: `data/predictions/baseline_val.json` ({"model": "baseline", "variant": "tuned", "script": "scripts/23_baseline.py", "params": {"yellow": 2.5, "thr": 16, "hole": 150, "area_min": 200, "area_bee": 600, "split_from": 1.7, "peak_window": 19, "peak_min": 4, "sigma": 1.5, "area_spread": 0.5, "naive_thr": 25}, "background_frames": 60}). Labels: `data/converted/v1.1_round1_reviewed/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.1787405785807798 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 154 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.645 [0.584, 0.704] | 0.237 [0.210, 0.270] |
| 2123 even | 6 (3) | 391 | 0.652 [0.572, 0.747] | 0.246 [0.208, 0.298] |
| 2123 sunny | 6 (3) | 349 | 0.639 [0.569, 0.704] | 0.232 [0.200, 0.277] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.806 [0.756, 0.851] | 0.731 [0.698, 0.763] | 0.767 [0.730, 0.800] | 541 / 130 / 199 | 0.71 (0.55) |
| 2123 even | 0.823 [0.745, 0.887] | 0.762 [0.726, 0.801] | 0.792 [0.745, 0.834] | 298 / 64 / 93 | 0.72 (0.56) |
| 2123 sunny | 0.786 [0.732, 0.842] | 0.696 [0.644, 0.748] | 0.739 [0.686, 0.785] | 243 / 66 / 106 | 0.71 (0.55) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -6.5 [-9.5, -1.5] | 7.0 [4.5, 9.5] | 14 |
| 2123 even | 64 | -6.0 [-10.5, +4.0] | 7.0 [3.0, 10.5] | 11 |
| 2123 sunny | 57 | -7.0 [-11.5, -1.5] | 7.0 [2.5, 11.5] | 14 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.579, 0.714] | [0.730, 0.799] |
| 2123 even | 3 | [0.545, 0.764] | [0.726, 0.831] |
| 2123 sunny | 3 | [0.556, 0.727] | [0.676, 0.794] |

## Paired difference: baseline_val minus baseline_naive_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

| subgroup | AP50 difference | AP50:95 difference |
|---|---|---|
| 2123 all | +0.635 [+0.574, +0.693] | +0.235 [+0.208, +0.268] |
| 2123 even | +0.636 [+0.551, +0.728] | +0.244 [+0.203, +0.296] |
| 2123 sunny | +0.634 [+0.564, +0.700] | +0.230 [+0.199, +0.275] |
