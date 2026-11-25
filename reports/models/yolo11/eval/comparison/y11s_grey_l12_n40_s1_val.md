# Level-1 mask scores - y11s_grey_l12_n40_s1_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y11s_grey_l12_n40_s1_val.json` ({"model": "y11s_grey_l12_n40_s1", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "4a101527f8fd948a86878b8e20ef4b2625c48fa12e2bc7209dab64ff8d4a0a9d", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y11s_grey_l12_n40_s1", "date": "2026-11-17T00:58:58", "model": "yolo11s-seg.pt", "variant": "y11s_grey", "subset": "n40", "dataset": "v1.2_round12_img2", "session": "session3_compare", "group": "A", "split": "split_v1", "n_train": 40, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 1}, "batch_requested": 4, "accumulate": 1, "epochs_run": 228, "best_fitness": 1.27367, "ultralytics_val_best": {"metrics/precision(B)": 0.9456378670509576, "metrics/recall(B)": 0.9680851063829787, "metrics/mAP50(B)": 0.9797105387800359, "metrics/mAP50-95(B)": 0.6695873154566001, "metrics/precision(M)": 0.9443389139368767, "metrics/recall(M)": 0.9667553191489362, "metrics/mAP50(M)": 0.9840540131902342, "metrics/mAP50-95(M)": 0.6036036387319379}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 9.3, "train_minutes": 22.8, "best_sha256": "4a101527f8fd948a86878b8e20ef4b2625c48fa12e2bc7209dab64ff8d4a0a9d", "data_yaml_sha256": "8f092a022357d045eacd2738a1cdef911e2b581aad493493688eb765cde1caed"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.5571707487106323 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 286 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.978 [0.969, 0.985] | 0.635 [0.620, 0.650] |
| 2123 even | 6 (3) | 391 | 0.975 [0.970, 0.988] | 0.650 [0.632, 0.672] |
| 2123 sunny | 6 (3) | 349 | 0.974 [0.962, 0.987] | 0.620 [0.598, 0.642] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.944 [0.926, 0.960] | 0.972 [0.959, 0.983] | 0.957 [0.944, 0.969] | 719 / 43 / 21 | 0.84 (0.73) |
| 2123 even | 0.960 [0.935, 0.980] | 0.974 [0.965, 0.987] | 0.967 [0.953, 0.978] | 381 / 16 / 10 | 0.84 (0.73) |
| 2123 sunny | 0.926 [0.903, 0.950] | 0.968 [0.943, 0.991] | 0.947 [0.924, 0.967] | 338 / 27 / 11 | 0.83 (0.71) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +2.0 [+1.0, +3.5] | 2.0 [1.0, 3.5] | 4 |
| 2123 even | 64 | +1.5 [-1.0, +3.0] | 2.0 [0.5, 3.0] | 4 |
| 2123 sunny | 57 | +2.5 [+1.0, +4.0] | 2.5 [1.0, 4.0] | 4 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.971, 0.983] | [0.951, 0.963] |
| 2123 even | 3 | [0.966, 0.989] | [0.959, 0.977] |
| 2123 sunny | 3 | [0.971, 0.983] | [0.941, 0.959] |

## Paired difference: y11s_grey_l12_n40_s1_val minus y26s_l12_n40_s1_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

F1, precision and recall: each model at its own best-F1 point (B: confidence >= 0.625).

| subgroup | AP50 difference | AP50:95 difference | F1 difference | precision difference | recall difference |
|---|---|---|---|---|---|
| 2123 all | +0.001 [-0.008, +0.011] | -0.002 [-0.012, +0.007] | -0.001 [-0.009, +0.007] | -0.015 [-0.028, -0.002] | +0.012 [+0.004, +0.019] |
| 2123 even | +0.002 [-0.003, +0.006] | -0.004 [-0.016, +0.005] | +0.003 [-0.011, +0.017] | -0.004 [-0.027, +0.017] | +0.010 [-0.003, +0.021] |
| 2123 sunny | -0.002 [-0.015, +0.015] | -0.002 [-0.016, +0.013] | -0.006 [-0.011, -0.001] | -0.025 [-0.037, -0.013] | +0.014 [+0.006, +0.024] |
