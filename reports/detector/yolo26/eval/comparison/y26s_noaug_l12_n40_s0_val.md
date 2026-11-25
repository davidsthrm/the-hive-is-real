# Level-1 mask scores - y26s_noaug_l12_n40_s0_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y26s_noaug_l12_n40_s0_val.json` ({"model": "y26s_noaug_l12_n40_s0", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "c63e6517d12d7bc60a38c912d2181f0b340d134e1bf063fe0cea222d2401e0d3", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_noaug_l12_n40_s0", "date": "2026-11-16T23:52:15", "model": "yolo26s-seg.pt", "variant": "y26s_noaug", "subset": "n40", "dataset": "v1.2_round12_img2", "session": "session3_compare", "group": "B", "split": "split_v1", "n_train": 40, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.0, "close_mosaic": 0, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.0, "flipud": 0.0, "degrees": 0.0, "translate": 0.0, "scale": 0.0, "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 0}, "batch_requested": 4, "accumulate": 1, "epochs_run": 122, "best_fitness": 1.2238, "ultralytics_val_best": {"metrics/precision(B)": 0.9437431824547821, "metrics/recall(B)": 0.9627659574468085, "metrics/mAP50(B)": 0.9745147865416104, "metrics/mAP50-95(B)": 0.6505239813663062, "metrics/precision(M)": 0.9510100634065779, "metrics/recall(M)": 0.9587765957446809, "metrics/mAP50(M)": 0.9815984638044645, "metrics/mAP50-95(M)": 0.5725550648298194}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 8.6, "train_minutes": 16.3, "best_sha256": "c63e6517d12d7bc60a38c912d2181f0b340d134e1bf063fe0cea222d2401e0d3", "data_yaml_sha256": "8f092a022357d045eacd2738a1cdef911e2b581aad493493688eb765cde1caed"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.7435129880905151 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 235 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.977 [0.967, 0.984] | 0.627 [0.610, 0.645] |
| 2123 even | 6 (3) | 391 | 0.978 [0.970, 0.985] | 0.635 [0.609, 0.666] |
| 2123 sunny | 6 (3) | 349 | 0.974 [0.959, 0.989] | 0.619 [0.601, 0.643] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.962 [0.947, 0.975] | 0.959 [0.946, 0.973] | 0.961 [0.947, 0.972] | 710 / 28 / 30 | 0.84 (0.73) |
| 2123 even | 0.964 [0.953, 0.977] | 0.967 [0.957, 0.981] | 0.966 [0.959, 0.972] | 378 / 14 / 13 | 0.84 (0.74) |
| 2123 sunny | 0.960 [0.931, 0.981] | 0.951 [0.925, 0.976] | 0.955 [0.929, 0.979] | 332 / 14 / 17 | 0.84 (0.73) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -0.5 [-1.0, +1.0] | 1.0 [1.0, 1.5] | 2 |
| 2123 even | 64 | +0.5 [-1.5, +1.5] | 1.0 [0.5, 2.0] | 2 |
| 2123 sunny | 57 | -1.0 [-1.5, +0.5] | 1.0 [0.5, 1.5] | 2 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.971, 0.982] | [0.950, 0.970] |
| 2123 even | 3 | [0.975, 0.983] | [0.961, 0.969] |
| 2123 sunny | 3 | [0.969, 0.993] | [0.933, 0.977] |

## Paired difference: y26s_noaug_l12_n40_s0_val minus y26s_l12_n40_s0_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

F1, precision and recall: each model at its own best-F1 point (B: confidence >= 0.559).

| subgroup | AP50 difference | AP50:95 difference | F1 difference | precision difference | recall difference |
|---|---|---|---|---|---|
| 2123 all | -0.007 [-0.015, -0.002] | -0.021 [-0.032, -0.009] | +0.003 [-0.002, +0.009] | +0.016 [+0.006, +0.025] | -0.009 [-0.019, -0.001] |
| 2123 even | -0.008 [-0.015, -0.002] | -0.026 [-0.042, -0.011] | -0.005 [-0.012, +0.001] | +0.002 [-0.012, +0.012] | -0.013 [-0.028, -0.003] |
| 2123 sunny | -0.007 [-0.021, +0.003] | -0.012 [-0.027, +0.005] | +0.013 [+0.003, +0.022] | +0.032 [+0.017, +0.045] | -0.006 [-0.017, +0.006] |
