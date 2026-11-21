# Level-1 mask scores - y11s_grey_l12_n40_s0_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y11s_grey_l12_n40_s0_val.json` ({"model": "y11s_grey_l12_n40_s0", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "130f2ad79a7dbbf3a414f0110a376f4593010e8061317a882d02c94b91e91d75", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y11s_grey_l12_n40_s0", "date": "2026-11-16T23:14:34", "model": "yolo11s-seg.pt", "variant": "y11s_grey", "subset": "n40", "dataset": "v1.2_round12_img2", "session": "session3_compare", "group": "A", "split": "split_v1", "n_train": 40, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 0}, "batch_requested": 4, "accumulate": 1, "epochs_run": 205, "best_fitness": 1.26697, "ultralytics_val_best": {"metrics/precision(B)": 0.9478878160550741, "metrics/recall(B)": 0.9534574468085106, "metrics/mAP50(B)": 0.980366398921101, "metrics/mAP50-95(B)": 0.6663290952119679, "metrics/precision(M)": 0.950531854593582, "metrics/recall(M)": 0.9561170212765957, "metrics/mAP50(M)": 0.9846837963461862, "metrics/mAP50-95(M)": 0.6001537246183006}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 9.6, "train_minutes": 19.4, "best_sha256": "130f2ad79a7dbbf3a414f0110a376f4593010e8061317a882d02c94b91e91d75", "data_yaml_sha256": "8f092a022357d045eacd2738a1cdef911e2b581aad493493688eb765cde1caed"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.5826604962348938 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 242 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.977 [0.965, 0.988] | 0.618 [0.599, 0.636] |
| 2123 even | 6 (3) | 391 | 0.990 [0.984, 0.996] | 0.637 [0.619, 0.662] |
| 2123 sunny | 6 (3) | 349 | 0.964 [0.943, 0.985] | 0.596 [0.566, 0.625] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.961 [0.949, 0.971] | 0.955 [0.939, 0.972] | 0.958 [0.946, 0.968] | 707 / 29 / 33 | 0.83 (0.72) |
| 2123 even | 0.967 [0.953, 0.979] | 0.964 [0.951, 0.980] | 0.965 [0.958, 0.974] | 377 / 13 / 14 | 0.83 (0.74) |
| 2123 sunny | 0.954 [0.935, 0.969] | 0.946 [0.915, 0.975] | 0.950 [0.925, 0.970] | 330 / 16 / 19 | 0.83 (0.71) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +0.0 [-2.0, +1.0] | 2.0 [0.0, 2.0] | 3 |
| 2123 even | 64 | +0.0 [-2.0, +2.0] | 1.5 [0.0, 2.5] | 3 |
| 2123 sunny | 57 | -1.0 [-2.0, +1.0] | 2.0 [0.0, 2.0] | 2 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.967, 0.988] | [0.948, 0.966] |
| 2123 even | 3 | [0.988, 0.995] | [0.961, 0.969] |
| 2123 sunny | 3 | [0.944, 0.988] | [0.929, 0.967] |

## Paired difference: y11s_grey_l12_n40_s0_val minus y26s_l12_n40_s0_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

F1, precision and recall: each model at its own best-F1 point (B: confidence >= 0.559).

| subgroup | AP50 difference | AP50:95 difference | F1 difference | precision difference | recall difference |
|---|---|---|---|---|---|
| 2123 all | -0.006 [-0.015, +0.002] | -0.030 [-0.043, -0.017] | +0.001 [-0.003, +0.005] | +0.015 [+0.005, +0.024] | -0.014 [-0.021, -0.006] |
| 2123 even | +0.005 [-0.004, +0.013] | -0.025 [-0.046, -0.005] | -0.005 [-0.008, -0.003] | +0.004 [-0.005, +0.012] | -0.015 [-0.023, -0.008] |
| 2123 sunny | -0.017 [-0.032, -0.003] | -0.035 [-0.047, -0.019] | +0.007 [-0.001, +0.016] | +0.026 [+0.006, +0.043] | -0.011 [-0.024, +0.003] |
