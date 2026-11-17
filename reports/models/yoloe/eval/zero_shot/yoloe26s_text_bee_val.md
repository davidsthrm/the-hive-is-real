# Level-1 mask scores - yoloe26s_text_bee_val on val

Written by `scripts/22_eval_masks.py` on 17.11.2026. Predictions: `data/predictions/yoloe26s_text_bee_val.json` ({"model": "yoloe26s_text_bee", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "48f24206bc8680d60cbbfa296b0140da849669b9515058b72f5a945142df0654", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.0010039015905931592 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 29 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.225 [0.197, 0.257] | 0.139 [0.124, 0.155] |
| 2123 even | 6 (3) | 391 | 0.241 [0.209, 0.277] | 0.151 [0.134, 0.173] |
| 2123 sunny | 6 (3) | 349 | 0.223 [0.168, 0.276] | 0.133 [0.108, 0.161] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.482 [0.441, 0.537] | 0.347 [0.289, 0.404] | 0.404 [0.368, 0.436] | 257 / 276 / 483 | 0.83 (0.68) |
| 2123 even | 0.540 [0.470, 0.641] | 0.343 [0.277, 0.391] | 0.419 [0.377, 0.461] | 134 / 114 / 257 | 0.84 (0.70) |
| 2123 sunny | 0.432 [0.390, 0.498] | 0.352 [0.249, 0.462] | 0.388 [0.317, 0.436] | 123 / 162 / 226 | 0.83 (0.68) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -20.5 [-27.0, -6.0] | 22.0 [14.0, 27.0] | 49 |
| 2123 even | 64 | -20.5 [-39.0, -10.5] | 20.5 [10.5, 39.0] | 48 |
| 2123 sunny | 57 | -15.5 [-36.5, +16.5] | 22.5 [9.5, 36.5] | 49 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.194, 0.258] | [0.371, 0.432] |
| 2123 even | 3 | [0.221, 0.285] | [0.392, 0.437] |
| 2123 sunny | 3 | [0.169, 0.285] | [0.320, 0.443] |

## Paired difference: yoloe26s_text_bee_val minus y26s_l12_n40_s0_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

| subgroup | AP50 difference | AP50:95 difference |
|---|---|---|
| 2123 all | -0.759 [-0.788, -0.727] | -0.509 [-0.535, -0.477] |
| 2123 even | -0.744 [-0.784, -0.705] | -0.511 [-0.542, -0.475] |
| 2123 sunny | -0.758 [-0.813, -0.713] | -0.498 [-0.541, -0.452] |
