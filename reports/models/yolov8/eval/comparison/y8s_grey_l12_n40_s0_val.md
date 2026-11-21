# Level-1 mask scores - y8s_grey_l12_n40_s0_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y8s_grey_l12_n40_s0_val.json` ({"model": "y8s_grey_l12_n40_s0", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "875b67049fedf3439564a958a87cb76f6bcfd6864509d9452dc26e2063309179", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y8s_grey_l12_n40_s0", "date": "2026-11-16T22:55:13", "model": "yolov8s-seg.pt", "variant": "y8s_grey", "subset": "n40", "dataset": "v1.2_round12_img2", "session": "session3_compare", "group": "A", "split": "split_v1", "n_train": 40, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 0}, "batch_requested": 4, "accumulate": 1, "epochs_run": 137, "best_fitness": 1.28274, "ultralytics_val_best": {"metrics/precision(B)": 0.9470121657835747, "metrics/recall(B)": 0.9506521148808383, "metrics/mAP50(B)": 0.9791815039320197, "metrics/mAP50-95(B)": 0.6767749735000999, "metrics/precision(M)": 0.9473717862459973, "metrics/recall(M)": 0.9534574468085106, "metrics/mAP50(M)": 0.9802457647736512, "metrics/mAP50-95(M)": 0.6044658205542464}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 8.9, "train_minutes": 12.8, "best_sha256": "875b67049fedf3439564a958a87cb76f6bcfd6864509d9452dc26e2063309179", "data_yaml_sha256": "8f092a022357d045eacd2738a1cdef911e2b581aad493493688eb765cde1caed"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.49439677596092224 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 269 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.977 [0.970, 0.983] | 0.644 [0.625, 0.664] |
| 2123 even | 6 (3) | 391 | 0.983 [0.975, 0.993] | 0.667 [0.648, 0.688] |
| 2123 sunny | 6 (3) | 349 | 0.971 [0.956, 0.985] | 0.621 [0.589, 0.653] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.935 [0.919, 0.951] | 0.968 [0.956, 0.979] | 0.951 [0.940, 0.963] | 716 / 50 / 24 | 0.84 (0.72) |
| 2123 even | 0.952 [0.936, 0.968] | 0.972 [0.959, 0.986] | 0.962 [0.954, 0.972] | 380 / 19 / 11 | 0.85 (0.75) |
| 2123 sunny | 0.916 [0.888, 0.942] | 0.963 [0.943, 0.984] | 0.939 [0.919, 0.962] | 336 / 31 / 13 | 0.84 (0.71) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +2.0 [+1.0, +3.0] | 2.0 [1.0, 3.0] | 5 |
| 2123 even | 64 | +2.0 [+0.0, +3.5] | 2.0 [1.0, 3.5] | 4 |
| 2123 sunny | 57 | +2.0 [+0.5, +4.0] | 2.0 [0.5, 4.0] | 5 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.973, 0.980] | [0.946, 0.958] |
| 2123 even | 3 | [0.980, 0.992] | [0.958, 0.967] |
| 2123 sunny | 3 | [0.963, 0.981] | [0.928, 0.954] |

## Paired difference: y8s_grey_l12_n40_s0_val minus y26s_l12_n40_s0_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

F1, precision and recall: each model at its own best-F1 point (B: confidence >= 0.559).

| subgroup | AP50 difference | AP50:95 difference | F1 difference | precision difference | recall difference |
|---|---|---|---|---|---|
| 2123 all | -0.007 [-0.015, -0.002] | -0.003 [-0.013, +0.008] | -0.006 [-0.020, +0.008] | -0.011 [-0.029, +0.006] | -0.001 [-0.015, +0.012] |
| 2123 even | -0.002 [-0.007, -0.001] | +0.006 [-0.006, +0.016] | -0.009 [-0.018, -0.003] | -0.010 [-0.025, +0.006] | -0.008 [-0.020, +0.005] |
| 2123 sunny | -0.010 [-0.031, +0.004] | -0.011 [-0.028, +0.004] | -0.004 [-0.031, +0.023] | -0.012 [-0.047, +0.020] | +0.006 [-0.018, +0.031] |
