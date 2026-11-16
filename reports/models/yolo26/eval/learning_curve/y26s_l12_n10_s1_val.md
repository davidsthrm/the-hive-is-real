# Level-1 mask scores - y26s_l12_n10_s1_val on val

Written by `scripts/22_eval_masks.py` on 16.11.2026. Predictions: `data/predictions/y26s_l12_n10_s1_val.json` ({"model": "y26s_l12_n10_s1", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "f1cc6ddcd300f288eba20238b7f637e069562febfd253ae2becf7b58e88adf5d", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_l12_n10_s1", "date": "2026-11-16T11:57:00", "model": "yolo26s-seg.pt", "variant": "grey", "subset": "n10", "dataset": "v1.2_round12_img2", "train_list_sha256": "9cbd271ef8e485b829e2578714772d3083ed6c67282c6806e51e3c74f7fe84c6", "split": "split_v1", "n_train": 10, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 1}, "batch_requested": 4, "accumulate": 1, "epochs_run": 251, "best_fitness": 1.28403, "ultralytics_val_best": {"metrics/precision(B)": 0.9567744675378625, "metrics/recall(B)": 0.941892932584422, "metrics/mAP50(B)": 0.9723105266994398, "metrics/mAP50-95(B)": 0.6665769466837043, "metrics/precision(M)": 0.9555412890123786, "metrics/recall(M)": 0.9401595744680851, "metrics/mAP50(M)": 0.9731686493185654, "metrics/mAP50-95(M)": 0.6175340919044491}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 10.9, "train_minutes": 15.0, "best_sha256": "f1cc6ddcd300f288eba20238b7f637e069562febfd253ae2becf7b58e88adf5d", "data_yaml_sha256": "817d79504c37ccec720b6eaec08253a23b44458f9c3c10d46c003e17db9e8d8b"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.4091576039791107 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 261 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.967 [0.953, 0.980] | 0.640 [0.621, 0.659] |
| 2123 even | 6 (3) | 391 | 0.974 [0.952, 0.988] | 0.657 [0.626, 0.686] |
| 2123 sunny | 6 (3) | 349 | 0.960 [0.936, 0.977] | 0.622 [0.600, 0.648] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.948 [0.934, 0.963] | 0.945 [0.928, 0.960] | 0.947 [0.933, 0.959] | 699 / 38 / 41 | 0.85 (0.73) |
| 2123 even | 0.966 [0.947, 0.987] | 0.949 [0.928, 0.972] | 0.957 [0.941, 0.976] | 371 / 13 / 20 | 0.85 (0.74) |
| 2123 sunny | 0.929 [0.906, 0.950] | 0.940 [0.915, 0.960] | 0.934 [0.912, 0.952] | 328 / 25 / 21 | 0.85 (0.71) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +0.0 [-1.0, +1.5] | 1.0 [1.0, 2.5] | 3 |
| 2123 even | 64 | -0.5 [-3.0, +1.5] | 1.5 [0.5, 3.0] | 3 |
| 2123 sunny | 57 | +0.5 [-1.0, +2.5] | 1.0 [0.5, 2.5] | 3 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.955, 0.980] | [0.937, 0.957] |
| 2123 even | 3 | [0.949, 0.995] | [0.939, 0.971] |
| 2123 sunny | 3 | [0.944, 0.975] | [0.918, 0.947] |

## Paired difference: y26s_l12_n10_s1_val minus baseline_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

| subgroup | AP50 difference | AP50:95 difference |
|---|---|---|
| 2123 all | +0.325 [+0.265, +0.390] | +0.404 [+0.364, +0.439] |
| 2123 even | +0.322 [+0.228, +0.410] | +0.411 [+0.365, +0.464] |
| 2123 sunny | +0.327 [+0.262, +0.402] | +0.393 [+0.330, +0.428] |
