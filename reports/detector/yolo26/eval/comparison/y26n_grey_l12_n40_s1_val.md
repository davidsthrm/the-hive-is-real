# Level-1 mask scores - y26n_grey_l12_n40_s1_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y26n_grey_l12_n40_s1_val.json` ({"model": "y26n_grey_l12_n40_s1", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "068295718e6467894a5e0be0c8e34c7e6b529416e0bd7bc5edf4035baf968338", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26n_grey_l12_n40_s1", "date": "2026-11-17T01:17:45", "model": "yolo26n-seg.pt", "variant": "y26n_grey", "subset": "n40", "dataset": "v1.2_round12_img2", "session": "session3_compare", "group": "A", "split": "split_v1", "n_train": 40, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 1}, "batch_requested": 4, "accumulate": 1, "epochs_run": 138, "best_fitness": 1.27618, "ultralytics_val_best": {"metrics/precision(B)": 0.9469060737916514, "metrics/recall(B)": 0.9507978723404256, "metrics/mAP50(B)": 0.9840100824485181, "metrics/mAP50-95(B)": 0.6767146251703052, "metrics/precision(M)": 0.9571464523574529, "metrics/recall(M)": 0.9428191489361702, "metrics/mAP50(M)": 0.9852803562760301, "metrics/mAP50-95(M)": 0.5995944118211486}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 9.4, "train_minutes": 18.8, "best_sha256": "068295718e6467894a5e0be0c8e34c7e6b529416e0bd7bc5edf4035baf968338", "data_yaml_sha256": "8f092a022357d045eacd2738a1cdef911e2b581aad493493688eb765cde1caed"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.39833739399909973 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 269 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.980 [0.975, 0.987] | 0.648 [0.637, 0.659] |
| 2123 even | 6 (3) | 391 | 0.981 [0.973, 0.990] | 0.665 [0.651, 0.681] |
| 2123 sunny | 6 (3) | 349 | 0.982 [0.973, 0.992] | 0.630 [0.614, 0.647] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.943 [0.925, 0.959] | 0.958 [0.943, 0.973] | 0.950 [0.937, 0.962] | 709 / 43 / 31 | 0.84 (0.73) |
| 2123 even | 0.940 [0.915, 0.964] | 0.959 [0.941, 0.979] | 0.949 [0.936, 0.964] | 375 / 24 / 16 | 0.85 (0.74) |
| 2123 sunny | 0.946 [0.924, 0.968] | 0.957 [0.930, 0.979] | 0.952 [0.929, 0.970] | 334 / 19 / 15 | 0.83 (0.72) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +1.5 [-0.5, +2.0] | 2.0 [1.0, 2.5] | 5 |
| 2123 even | 64 | +2.0 [-1.0, +4.5] | 3.0 [1.0, 4.5] | 5 |
| 2123 sunny | 57 | +1.0 [-1.0, +2.0] | 1.5 [0.5, 2.0] | 2 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.975, 0.987] | [0.942, 0.959] |
| 2123 even | 3 | [0.973, 0.995] | [0.940, 0.958] |
| 2123 sunny | 3 | [0.978, 0.991] | [0.933, 0.967] |

## Paired difference: y26n_grey_l12_n40_s1_val minus y26s_l12_n40_s1_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

F1, precision and recall: each model at its own best-F1 point (B: confidence >= 0.625).

| subgroup | AP50 difference | AP50:95 difference | F1 difference | precision difference | recall difference |
|---|---|---|---|---|---|
| 2123 all | +0.003 [-0.002, +0.011] | +0.011 [-0.001, +0.021] | -0.008 [-0.016, +0.000] | -0.015 [-0.027, -0.003] | -0.001 [-0.011, +0.007] |
| 2123 even | +0.008 [-0.003, +0.011] | +0.011 [-0.002, +0.023] | -0.015 [-0.027, +0.000] | -0.024 [-0.042, -0.002] | -0.005 [-0.020, +0.010] |
| 2123 sunny | +0.006 [+0.001, +0.015] | +0.009 [-0.008, +0.025] | -0.001 [-0.009, +0.008] | -0.005 [-0.018, +0.009] | +0.003 [-0.006, +0.012] |
