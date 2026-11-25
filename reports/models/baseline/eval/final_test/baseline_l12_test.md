# Level-1 mask scores - baseline_l12 on test

Written by `scripts/22_eval_masks.py` on 25.11.2026. Predictions: `data/predictions/baseline_test.json` ({"model": "baseline_rec2123", "variant": "tuned", "script": "scripts/23_baseline.py", "params": {"yellow": 2.5, "thr": 16, "hole": 150, "area_min": 200, "area_bee": 600, "split_from": 1.7, "peak_window": 19, "peak_min": 4, "sigma": 1.5, "area_spread": 0.5, "naive_thr": 25}, "bee_scale": false, "params_per_rec": {"2123": {"yellow": 2.5, "thr": 16, "hole": 150, "area_min": 200, "area_bee": 600, "split_from": 1.7, "peak_window": 19, "peak_min": 4, "sigma": 1.5, "area_spread": 0.5, "naive_thr": 25}}, "background_frames": 60, "parts": ["data/predictions/baseline_rec2123_test.json", "data/predictions/baseline_rec2125_test.json"]}). Labels: `data/converted/v1.2_round12_img2/coco/test.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.1787405785807798 (given); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 343 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 20 (10) | 1313 | 0.687 [0.641, 0.739] | 0.267 [0.244, 0.292] |
| 2123 even | 10 (5) | 720 | 0.683 [0.608, 0.762] | 0.278 [0.238, 0.324] |
| 2123 sunny | 10 (5) | 593 | 0.695 [0.643, 0.752] | 0.257 [0.240, 0.282] |
| 2125 | 20 (20) | 606 | 0.303 [0.263, 0.350] | 0.094 [0.080, 0.109] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.808 [0.779, 0.838] | 0.772 [0.740, 0.801] | 0.789 [0.761, 0.817] | 1013 / 241 / 300 | 0.72 (0.57) |
| 2123 even | 0.811 [0.765, 0.856] | 0.765 [0.717, 0.809] | 0.788 [0.742, 0.829] | 551 / 128 / 169 | 0.72 (0.58) |
| 2123 sunny | 0.803 [0.772, 0.835] | 0.779 [0.736, 0.818] | 0.791 [0.757, 0.821] | 462 / 113 / 131 | 0.71 (0.56) |
| 2125 | 0.475 [0.434, 0.515] | 0.624 [0.579, 0.664] | 0.540 [0.497, 0.580] | 378 / 417 / 228 | 0.70 (0.53) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 66 | -3.5 [-5.0, -2.0] | 5.0 [3.0, 6.0] | 8 |
| 2123 even | 70 | -4.5 [-6.5, -2.0] | 5.0 [3.0, 7.0] | 8 |
| 2123 sunny | 59 | -3.0 [-5.5, +3.0] | 4.5 [3.0, 7.0] | 8 |
| 2125 | 30 | +9.5 [+8.0, +12.0] | 9.5 [8.0, 12.0] | 15 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 10 | [0.656, 0.730] | [0.769, 0.812] |
| 2123 even | 5 | [0.633, 0.746] | [0.757, 0.819] |
| 2123 sunny | 5 | [0.658, 0.757] | [0.765, 0.818] |
| 2125 | 20 | [0.264, 0.352] | [0.499, 0.582] |

## Gap between recordings (2123 all minus 2125)

AP50 +0.384 [+0.316, +0.449] (sequences resampled: [+0.327, +0.442]), F1 +0.250 [+0.199, +0.300] (sequences resampled: [+0.205, +0.297]). One unseen setup only: no claim about robustness in general.
