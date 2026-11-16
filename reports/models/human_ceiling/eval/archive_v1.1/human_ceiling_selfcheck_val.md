# Level-1 mask scores - human_ceiling_selfcheck on val

Written by `scripts/22_eval_masks.py` on 11.11.2026. Predictions: `data/labelling/selfcheck`. Labels: `data/converted/v1.1_round1_reviewed_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: every sure bee of the second labelling counts (hand labels have no confidence); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 15 detections there count neither right nor wrong. Second labelling: 5 first-labelling bees lie in its crowd/unsure regions and are ignored too.

All detections share one confidence value (hand labels, or nothing to rank), so AP is not reported.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 2 (2) | 126 | - | - |
| 2123 even | 1 (1) | 66 | - | - |
| 2123 sunny | 1 (1) | 60 | - | - |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.968 [0.968, 0.968] | 0.968 [0.968, 0.968] | 0.968 [0.968, 0.968] | 122 / 4 / 4 | 0.91 (0.79) |
| 2123 even | 0.969 [0.969, 0.969] | 0.955 [0.955, 0.955] | 0.962 [0.962, 0.962] | 63 / 2 / 3 | 0.91 (0.79) |
| 2123 sunny | 0.967 [0.967, 0.967] | 0.983 [0.983, 0.983] | 0.975 [0.975, 0.975] | 59 / 2 / 1 | 0.90 (0.79) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 63 | -0.5 [-0.5, -0.5] | 0.5 [0.5, 0.5] | 1 |
| 2123 even | 66 | -1.0 [-1.0, -1.0] | 1.0 [1.0, 1.0] | 1 |
| 2123 sunny | 60 | +0.0 [+0.0, +0.0] | 0.0 [0.0, 0.0] | 0 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 2 | - | [0.968, 0.968] |
| 2123 even | 1 | - | [0.962, 0.962] |
| 2123 sunny | 1 | - | [0.975, 0.975] |
