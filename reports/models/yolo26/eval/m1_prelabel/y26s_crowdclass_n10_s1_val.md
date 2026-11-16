# Level-1 mask scores - y26s_crowdclass_n10_s1_val on val

Written by `scripts/22_eval_masks.py` on 11.11.2026. Predictions: `data/predictions/y26s_crowdclass_n10_s1_val.json` ({"model": "y26s_crowdclass_n10_s1", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "ca715034e8c899ea9281471d0e2c68ed50d44087e8e28d8d9e700c337d8ecebf", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_crowdclass_n10_s1", "date": "2026-11-10T23:18:18", "model": "yolo26s-seg.pt", "variant": "crowdclass", "dataset": "v1.1_round1_reviewed_img2_crowdclass", "split": "split_v1", "n_train": 10, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 1}, "batch_requested": 4, "accumulate": 1, "epochs_run": 243, "best_fitness": 0.79132, "ultralytics_val_best": {"metrics/precision(B)": 0.7445254534017066, "metrics/recall(B)": 0.6423320801301835, "metrics/mAP50(B)": 0.6770496900153603, "metrics/mAP50-95(B)": 0.4107648352749454, "metrics/precision(M)": 0.7347152370924204, "metrics/recall(M)": 0.6720565126125431, "metrics/mAP50(M)": 0.6894818093544707, "metrics/mAP50-95(M)": 0.37968503492769023}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 11.4, "train_minutes": 15.5, "best_sha256": "ca715034e8c899ea9281471d0e2c68ed50d44087e8e28d8d9e700c337d8ecebf", "data_yaml_sha256": "aa19e2015adebe808c7e83e24d87ca8f18d036e3355ae1dee57b9629485fd4a1"}}). Labels: `data/converted/v1.1_round1_reviewed_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.4006218910217285 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 51 detections there count neither right nor wrong. Detections of other classes dropped: 551.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.962 [0.944, 0.976] | 0.628 [0.609, 0.646] |
| 2123 even | 6 (3) | 391 | 0.968 [0.959, 0.980] | 0.631 [0.599, 0.659] |
| 2123 sunny | 6 (3) | 349 | 0.953 [0.919, 0.978] | 0.627 [0.610, 0.647] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.961 [0.951, 0.973] | 0.908 [0.881, 0.934] | 0.934 [0.917, 0.949] | 672 / 27 / 68 | 0.85 (0.72) |
| 2123 even | 0.960 [0.952, 0.971] | 0.923 [0.891, 0.954] | 0.941 [0.923, 0.961] | 361 / 15 / 30 | 0.84 (0.72) |
| 2123 sunny | 0.963 [0.943, 0.984] | 0.891 [0.838, 0.933] | 0.926 [0.894, 0.950] | 311 / 12 / 38 | 0.85 (0.72) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -3.5 [-5.0, -0.5] | 3.5 [2.0, 5.0] | 10 |
| 2123 even | 64 | -1.5 [-4.5, +0.0] | 1.5 [0.0, 4.5] | 5 |
| 2123 sunny | 57 | -4.5 [-8.0, -0.5] | 4.5 [2.5, 8.0] | 10 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.948, 0.978] | [0.916, 0.953] |
| 2123 even | 3 | [0.951, 0.988] | [0.916, 0.957] |
| 2123 sunny | 3 | [0.925, 0.990] | [0.892, 0.958] |

## Paired difference: y26s_crowdclass_n10_s1_val minus baseline_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

| subgroup | AP50 difference | AP50:95 difference |
|---|---|---|
| 2123 all | +0.317 [+0.257, +0.380] | +0.391 [+0.355, +0.427] |
| 2123 even | +0.315 [+0.220, +0.403] | +0.385 [+0.334, +0.441] |
| 2123 sunny | +0.314 [+0.264, +0.384] | +0.395 [+0.348, +0.425] |
