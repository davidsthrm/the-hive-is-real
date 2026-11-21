# Level-1 mask scores - y26s_noaug_l12_n40_s1_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y26s_noaug_l12_n40_s1_val.json` ({"model": "y26s_noaug_l12_n40_s1", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "5fefc0b6bd028848bdec0e86350e944595bfdc4ae5727cb3cc5109e0d74c3cdb", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_noaug_l12_n40_s1", "date": "2026-11-17T01:05:01", "model": "yolo26s-seg.pt", "variant": "y26s_noaug", "subset": "n40", "dataset": "v1.2_round12_img2", "session": "session3_compare", "group": "B", "split": "split_v1", "n_train": 40, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.0, "close_mosaic": 0, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.0, "flipud": 0.0, "degrees": 0.0, "translate": 0.0, "scale": 0.0, "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 1}, "batch_requested": 4, "accumulate": 1, "epochs_run": 130, "best_fitness": 1.2362, "ultralytics_val_best": {"metrics/precision(B)": 0.940703343546709, "metrics/recall(B)": 0.9704264225540821, "metrics/mAP50(B)": 0.9755753429948069, "metrics/mAP50-95(B)": 0.6513692270040938, "metrics/precision(M)": 0.945669110571225, "metrics/recall(M)": 0.9667553191489362, "metrics/mAP50(M)": 0.9765918409702693, "metrics/mAP50-95(M)": 0.5845238961394819}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 8.6, "train_minutes": 17.1, "best_sha256": "5fefc0b6bd028848bdec0e86350e944595bfdc4ae5727cb3cc5109e0d74c3cdb", "data_yaml_sha256": "8f092a022357d045eacd2738a1cdef911e2b581aad493493688eb765cde1caed"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.7451959848403931 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 239 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.979 [0.966, 0.985] | 0.617 [0.601, 0.635] |
| 2123 even | 6 (3) | 391 | 0.981 [0.973, 0.988] | 0.627 [0.603, 0.657] |
| 2123 sunny | 6 (3) | 349 | 0.971 [0.954, 0.987] | 0.608 [0.589, 0.628] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.963 [0.946, 0.978] | 0.955 [0.940, 0.969] | 0.959 [0.945, 0.970] | 707 / 27 / 33 | 0.83 (0.73) |
| 2123 even | 0.969 [0.947, 0.987] | 0.964 [0.953, 0.979] | 0.967 [0.955, 0.979] | 377 / 12 / 14 | 0.83 (0.74) |
| 2123 sunny | 0.957 [0.928, 0.977] | 0.946 [0.916, 0.971] | 0.951 [0.925, 0.968] | 330 / 15 / 19 | 0.83 (0.71) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -0.5 [-2.0, +1.0] | 1.5 [1.0, 2.5] | 4 |
| 2123 even | 64 | +0.0 [-2.5, +2.0] | 1.5 [0.0, 3.0] | 3 |
| 2123 sunny | 57 | -1.0 [-3.0, +1.5] | 1.5 [1.0, 3.0] | 4 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.969, 0.984] | [0.950, 0.967] |
| 2123 even | 3 | [0.977, 0.986] | [0.965, 0.968] |
| 2123 sunny | 3 | [0.958, 0.994] | [0.933, 0.967] |

## Paired difference: y26s_noaug_l12_n40_s1_val minus y26s_l12_n40_s1_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

F1, precision and recall: each model at its own best-F1 point (B: confidence >= 0.625).

| subgroup | AP50 difference | AP50:95 difference | F1 difference | precision difference | recall difference |
|---|---|---|---|---|---|
| 2123 all | +0.002 [-0.010, +0.012] | -0.020 [-0.031, -0.010] | +0.000 [-0.006, +0.007] | +0.005 [-0.007, +0.016] | -0.004 [-0.012, +0.004] |
| 2123 even | +0.007 [-0.007, +0.014] | -0.027 [-0.043, -0.013] | +0.002 [-0.007, +0.009] | +0.005 [-0.008, +0.017] | +0.000 [-0.014, +0.011] |
| 2123 sunny | -0.005 [-0.015, +0.012] | -0.013 [-0.026, -0.000] | -0.002 [-0.015, +0.010] | +0.005 [-0.015, +0.024] | -0.009 [-0.017, +0.003] |
