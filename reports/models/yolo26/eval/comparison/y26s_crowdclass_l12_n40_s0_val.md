# Level-1 mask scores - y26s_crowdclass_l12_n40_s0_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y26s_crowdclass_l12_n40_s0_val.json` ({"model": "y26s_crowdclass_l12_n40_s0", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "d405bfe7dbe2f139bd7c25d2da861e3d13d4415ae8252d8f39d796a0abf91fab", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_crowdclass_l12_n40_s0", "date": "2026-11-16T23:08:55", "model": "yolo26s-seg.pt", "variant": "y26s_crowdclass", "subset": "n40", "dataset": "v1.2_round12_img2_crowdclass", "session": "session3_compare", "group": "B", "split": "split_v1", "n_train": 40, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 0}, "batch_requested": 4, "accumulate": 1, "epochs_run": 157, "best_fitness": 0.79795, "ultralytics_val_best": {"metrics/precision(B)": 0.8181176992621793, "metrics/recall(B)": 0.6311151483368295, "metrics/mAP50(B)": 0.6777211063903121, "metrics/mAP50-95(B)": 0.4114508359157159, "metrics/precision(M)": 0.8252722902731594, "metrics/recall(M)": 0.6388222954749775, "metrics/mAP50(M)": 0.7004151638390257, "metrics/mAP50-95(M)": 0.3871085972841946}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 12.1, "train_minutes": 25.7, "best_sha256": "d405bfe7dbe2f139bd7c25d2da861e3d13d4415ae8252d8f39d796a0abf91fab", "data_yaml_sha256": "6589b48a3e5bfa575a8c7323fb1a74eaedc4dd8076253156d8441d7e3f3ebd2c"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.4509812891483307 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 77 detections there count neither right nor wrong. Detections of other classes dropped: 968.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.980 [0.968, 0.985] | 0.654 [0.640, 0.669] |
| 2123 even | 6 (3) | 391 | 0.983 [0.973, 0.987] | 0.669 [0.647, 0.690] |
| 2123 sunny | 6 (3) | 349 | 0.977 [0.960, 0.992] | 0.639 [0.620, 0.660] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.958 [0.943, 0.974] | 0.934 [0.909, 0.956] | 0.946 [0.928, 0.963] | 691 / 30 / 49 | 0.85 (0.74) |
| 2123 even | 0.971 [0.954, 0.989] | 0.944 [0.912, 0.973] | 0.957 [0.936, 0.977] | 369 / 11 / 22 | 0.85 (0.75) |
| 2123 sunny | 0.944 [0.919, 0.970] | 0.923 [0.885, 0.958] | 0.933 [0.903, 0.962] | 322 / 19 / 27 | 0.85 (0.73) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -1.0 [-3.5, -0.5] | 1.5 [1.0, 3.5] | 4 |
| 2123 even | 64 | -1.0 [-4.0, +1.0] | 1.5 [0.5, 4.0] | 4 |
| 2123 sunny | 57 | -1.0 [-3.5, +0.5] | 1.5 [1.0, 3.5] | 4 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.970, 0.984] | [0.931, 0.963] |
| 2123 even | 3 | [0.973, 0.995] | [0.934, 0.975] |
| 2123 sunny | 3 | [0.965, 0.994] | [0.913, 0.967] |

## Paired difference: y26s_crowdclass_l12_n40_s0_val minus y26s_l12_n40_s0_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

F1, precision and recall: each model at its own best-F1 point (B: confidence >= 0.559).

| subgroup | AP50 difference | AP50:95 difference | F1 difference | precision difference | recall difference |
|---|---|---|---|---|---|
| 2123 all | -0.004 [-0.013, -0.000] | +0.006 [-0.007, +0.020] | -0.011 [-0.025, +0.002] | +0.012 [+0.003, +0.022] | -0.035 [-0.055, -0.015] |
| 2123 even | -0.003 [-0.013, +0.001] | +0.007 [-0.010, +0.019] | -0.014 [-0.031, +0.005] | +0.009 [-0.001, +0.020] | -0.036 [-0.063, -0.008] |
| 2123 sunny | -0.004 [-0.022, +0.007] | +0.008 [-0.010, +0.026] | -0.009 [-0.028, +0.012] | +0.017 [-0.002, +0.033] | -0.034 [-0.060, -0.003] |
