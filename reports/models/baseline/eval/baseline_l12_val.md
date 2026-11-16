# Level-1 mask scores - baseline_l12 on val

Written by `scripts/22_eval_masks.py` on 15.11.2026. Predictions: `data/predictions/baseline_val.json` ({"model": "baseline", "variant": "tuned", "script": "scripts/23_baseline.py", "params": {"yellow": 2.5, "thr": 16, "hole": 150, "area_min": 200, "area_bee": 600, "split_from": 1.7, "peak_window": 19, "peak_min": 4, "sigma": 1.5, "area_spread": 0.5, "naive_thr": 25}, "background_frames": 60}). Labels: `data/converted/v1.2_round1_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.1787405785807798 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 153 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.642 [0.583, 0.701] | 0.236 [0.210, 0.269] |
| 2123 even | 6 (3) | 391 | 0.652 [0.572, 0.747] | 0.246 [0.208, 0.298] |
| 2123 sunny | 6 (3) | 349 | 0.634 [0.566, 0.701] | 0.230 [0.200, 0.275] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.805 [0.755, 0.850] | 0.731 [0.698, 0.763] | 0.766 [0.730, 0.799] | 541 / 131 / 199 | 0.71 (0.55) |
| 2123 even | 0.823 [0.745, 0.887] | 0.762 [0.726, 0.801] | 0.792 [0.745, 0.834] | 298 / 64 / 93 | 0.72 (0.56) |
| 2123 sunny | 0.784 [0.729, 0.840] | 0.696 [0.644, 0.748] | 0.737 [0.686, 0.784] | 243 / 67 / 106 | 0.71 (0.55) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -6.5 [-9.5, -1.0] | 7.0 [4.0, 9.5] | 14 |
| 2123 even | 64 | -6.0 [-10.5, +4.0] | 7.0 [3.0, 10.5] | 11 |
| 2123 sunny | 57 | -7.0 [-11.5, -1.0] | 7.0 [2.0, 11.5] | 14 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.578, 0.711] | [0.729, 0.799] |
| 2123 even | 3 | [0.545, 0.764] | [0.726, 0.831] |
| 2123 sunny | 3 | [0.547, 0.727] | [0.673, 0.794] |
