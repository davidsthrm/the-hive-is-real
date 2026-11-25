# Level-1 mask scores - sam3_text_bee_i1008_val on val

Written by `scripts/22_eval_masks.py` on 17.11.2026. Predictions: `data/predictions/sam3_text_bee_i1008_val.json` ({"model": "sam3_text_bee", "script": "scripts/37_sam.py", "weights": "data/models/sam3/sam3.pt", "prompt": "bee", "conf": 0.05, "imgsz": 1008, "device": "mps", "images": "data/images_v2", "seconds_per_frame_p50": 1.6367133125313558, "run_info": {"model": "sam3.pt", "variant": "sam3_zero_shot", "n_train": 0}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.556908130645752 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 179 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.958 [0.944, 0.971] | 0.688 [0.672, 0.704] |
| 2123 even | 6 (3) | 391 | 0.953 [0.933, 0.974] | 0.701 [0.677, 0.725] |
| 2123 sunny | 6 (3) | 349 | 0.956 [0.941, 0.980] | 0.675 [0.655, 0.696] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.946 [0.936, 0.956] | 0.930 [0.915, 0.945] | 0.938 [0.929, 0.948] | 688 / 39 / 52 | 0.88 (0.75) |
| 2123 even | 0.970 [0.953, 0.982] | 0.913 [0.893, 0.935] | 0.941 [0.932, 0.951] | 357 / 11 / 34 | 0.88 (0.79) |
| 2123 sunny | 0.922 [0.911, 0.933] | 0.948 [0.928, 0.975] | 0.935 [0.920, 0.952] | 331 / 28 / 18 | 0.87 (0.74) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +0.0 [-1.0, +0.5] | 1.5 [0.5, 4.0] | 8 |
| 2123 even | 64 | -3.5 [-7.0, -0.5] | 3.5 [0.5, 7.0] | 8 |
| 2123 sunny | 57 | +1.0 [+0.0, +3.0] | 1.0 [0.0, 3.0] | 4 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.947, 0.970] | [0.930, 0.947] |
| 2123 even | 3 | [0.941, 0.966] | [0.933, 0.945] |
| 2123 sunny | 3 | [0.946, 0.978] | [0.918, 0.954] |

## Paired difference: sam3_text_bee_i1008_val minus y26s_l12_n40_s0_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

| subgroup | AP50 difference | AP50:95 difference |
|---|---|---|
| 2123 all | -0.025 [-0.038, -0.015] | +0.040 [+0.030, +0.049] |
| 2123 even | -0.033 [-0.047, -0.014] | +0.039 [+0.021, +0.050] |
| 2123 sunny | -0.025 [-0.037, -0.006] | +0.044 [+0.036, +0.052] |
