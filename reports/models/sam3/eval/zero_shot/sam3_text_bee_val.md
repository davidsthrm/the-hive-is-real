# Level-1 mask scores - sam3_text_bee_val on val

Written by `scripts/22_eval_masks.py` on 17.11.2026. Predictions: `data/predictions/sam3_text_bee_val.json` ({"model": "sam3_text_bee", "script": "scripts/37_sam.py", "weights": "data/models/sam3/sam3.pt", "prompt": "bee", "conf": 0.05, "device": "mps", "images": "data/images_v2", "seconds_per_frame_p50": 0.6534375000046566, "run_info": {"model": "sam3.pt", "variant": "sam3_zero_shot", "n_train": 0}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.38269302248954773 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 115 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.937 [0.918, 0.951] | 0.620 [0.601, 0.643] |
| 2123 even | 6 (3) | 391 | 0.942 [0.923, 0.965] | 0.633 [0.599, 0.672] |
| 2123 sunny | 6 (3) | 349 | 0.925 [0.905, 0.957] | 0.609 [0.595, 0.631] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.941 [0.932, 0.948] | 0.923 [0.894, 0.950] | 0.932 [0.918, 0.945] | 683 / 43 / 57 | 0.86 (0.70) |
| 2123 even | 0.958 [0.948, 0.966] | 0.934 [0.897, 0.965] | 0.946 [0.925, 0.964] | 365 / 16 / 26 | 0.86 (0.70) |
| 2123 sunny | 0.922 [0.907, 0.934] | 0.911 [0.871, 0.958] | 0.916 [0.899, 0.938] | 318 / 27 / 31 | 0.85 (0.70) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -1.0 [-2.0, +1.0] | 1.5 [1.0, 4.5] | 8 |
| 2123 even | 64 | -0.5 [-4.0, +1.0] | 1.0 [0.5, 4.0] | 7 |
| 2123 sunny | 57 | -1.5 [-5.0, +4.5] | 3.0 [1.5, 6.5] | 8 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.917, 0.950] | [0.920, 0.947] |
| 2123 even | 3 | [0.917, 0.970] | [0.927, 0.967] |
| 2123 sunny | 3 | [0.906, 0.959] | [0.905, 0.940] |

## Paired difference: sam3_text_bee_val minus y26s_l12_n40_s0_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

| subgroup | AP50 difference | AP50:95 difference |
|---|---|---|
| 2123 all | -0.047 [-0.063, -0.035] | -0.027 [-0.043, -0.010] |
| 2123 even | -0.044 [-0.062, -0.023] | -0.029 [-0.050, -0.008] |
| 2123 sunny | -0.056 [-0.073, -0.034] | -0.022 [-0.049, +0.008] |
