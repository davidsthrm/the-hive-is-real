# Level-1 mask scores - y26s_l12_n10_s0_val on val

Written by `scripts/22_eval_masks.py` on 16.11.2026. Predictions: `data/predictions/y26s_l12_n10_s0_val.json` ({"model": "y26s_l12_n10_s0", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "4baf862ee8a7cbcba67bcea5c0f3e4831ac685a1cb38cb5d10fb265b7ffe631d", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_l12_n10_s0", "date": "2026-11-16T11:42:00", "model": "yolo26s-seg.pt", "variant": "grey", "subset": "n10", "dataset": "v1.2_round12_img2", "train_list_sha256": "9cbd271ef8e485b829e2578714772d3083ed6c67282c6806e51e3c74f7fe84c6", "split": "split_v1", "n_train": 10, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 0}, "batch_requested": 4, "accumulate": 1, "epochs_run": 273, "best_fitness": 1.28159, "ultralytics_val_best": {"metrics/precision(B)": 0.941110580576196, "metrics/recall(B)": 0.9521276595744681, "metrics/mAP50(B)": 0.9803074382756918, "metrics/mAP50-95(B)": 0.670872123558044, "metrics/precision(M)": 0.9416956860129102, "metrics/recall(M)": 0.9547872340425532, "metrics/mAP50(M)": 0.9818310783203928, "metrics/mAP50-95(M)": 0.6102646578759856}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 10.7, "train_minutes": 16.9, "best_sha256": "4baf862ee8a7cbcba67bcea5c0f3e4831ac685a1cb38cb5d10fb265b7ffe631d", "data_yaml_sha256": "817d79504c37ccec720b6eaec08253a23b44458f9c3c10d46c003e17db9e8d8b"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.48594003915786743 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 269 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.971 [0.965, 0.983] | 0.656 [0.637, 0.678] |
| 2123 even | 6 (3) | 391 | 0.982 [0.970, 0.993] | 0.678 [0.647, 0.707] |
| 2123 sunny | 6 (3) | 349 | 0.966 [0.954, 0.982] | 0.636 [0.609, 0.665] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.942 [0.925, 0.957] | 0.958 [0.944, 0.972] | 0.950 [0.936, 0.963] | 709 / 44 / 31 | 0.85 (0.72) |
| 2123 even | 0.959 [0.940, 0.979] | 0.962 [0.943, 0.984] | 0.960 [0.943, 0.980] | 376 / 16 / 15 | 0.86 (0.74) |
| 2123 sunny | 0.922 [0.898, 0.948] | 0.954 [0.935, 0.973] | 0.938 [0.919, 0.958] | 333 / 28 / 16 | 0.85 (0.71) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +1.0 [+0.0, +2.0] | 1.5 [1.0, 3.0] | 4 |
| 2123 even | 64 | +1.0 [-1.5, +1.5] | 1.0 [0.5, 2.5] | 3 |
| 2123 sunny | 57 | +2.5 [-0.5, +3.5] | 2.5 [0.5, 3.5] | 4 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.966, 0.983] | [0.939, 0.965] |
| 2123 even | 3 | [0.964, 0.994] | [0.943, 0.979] |
| 2123 sunny | 3 | [0.946, 0.992] | [0.926, 0.963] |

## Paired difference: y26s_l12_n10_s0_val minus baseline_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

| subgroup | AP50 difference | AP50:95 difference |
|---|---|---|
| 2123 all | +0.329 [+0.273, +0.392] | +0.420 [+0.379, +0.457] |
| 2123 even | +0.330 [+0.234, +0.412] | +0.431 [+0.384, +0.484] |
| 2123 sunny | +0.332 [+0.274, +0.401] | +0.406 [+0.337, +0.445] |
