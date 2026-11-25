# Level-1 mask scores - y26s_l12_n20_s0_val on val

Written by `scripts/22_eval_masks.py` on 16.11.2026. Predictions: `data/predictions/y26s_l12_n20_s0_val.json` ({"model": "y26s_l12_n20_s0", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "22636a222ad31415f8842c26a0889e2356159935fcaf2b74ca52f5b7bd6db963", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_l12_n20_s0", "date": "2026-11-16T12:10:31", "model": "yolo26s-seg.pt", "variant": "grey", "subset": "n20", "dataset": "v1.2_round12_img2", "train_list_sha256": "3bf6a1f1233f25cefee12b0b064d5c2031cdc3b93e82dae5e56dd23d46110670", "split": "split_v1", "n_train": 20, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 0}, "batch_requested": 4, "accumulate": 1, "epochs_run": 147, "best_fitness": 1.2851, "ultralytics_val_best": {"metrics/precision(B)": 0.9580464593515996, "metrics/recall(B)": 0.9413732881817989, "metrics/mAP50(B)": 0.983458370925214, "metrics/mAP50-95(B)": 0.68062367619307, "metrics/precision(M)": 0.9607531393934319, "metrics/recall(M)": 0.944032862649884, "metrics/mAP50(M)": 0.9831927216663409, "metrics/mAP50-95(M)": 0.6029941617232657}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 11.4, "train_minutes": 13.5, "best_sha256": "22636a222ad31415f8842c26a0889e2356159935fcaf2b74ca52f5b7bd6db963", "data_yaml_sha256": "f0534cb5a6d6d71dd3acbbceafe836a64a84516a6d3abfbb2e57d10a11b9c4fe"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.4355003237724304 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 250 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.978 [0.968, 0.985] | 0.646 [0.628, 0.662] |
| 2123 even | 6 (3) | 391 | 0.984 [0.978, 0.994] | 0.667 [0.644, 0.692] |
| 2123 sunny | 6 (3) | 349 | 0.967 [0.951, 0.983] | 0.622 [0.599, 0.646] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.958 [0.938, 0.973] | 0.951 [0.933, 0.970] | 0.955 [0.938, 0.969] | 704 / 31 / 36 | 0.85 (0.73) |
| 2123 even | 0.974 [0.963, 0.987] | 0.964 [0.940, 0.984] | 0.969 [0.958, 0.981] | 377 / 10 / 14 | 0.85 (0.75) |
| 2123 sunny | 0.940 [0.902, 0.969] | 0.937 [0.905, 0.966] | 0.938 [0.905, 0.964] | 327 / 21 / 22 | 0.85 (0.72) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +0.5 [-1.5, +2.0] | 2.0 [1.0, 2.0] | 4 |
| 2123 even | 64 | +0.0 [-2.5, +2.0] | 1.5 [1.0, 3.0] | 4 |
| 2123 sunny | 57 | +0.5 [-3.0, +2.0] | 2.0 [0.5, 3.0] | 4 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.970, 0.983] | [0.943, 0.966] |
| 2123 even | 3 | [0.982, 0.996] | [0.957, 0.979] |
| 2123 sunny | 3 | [0.952, 0.988] | [0.915, 0.957] |

## Paired difference: y26s_l12_n20_s0_val minus baseline_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

| subgroup | AP50 difference | AP50:95 difference |
|---|---|---|
| 2123 all | +0.336 [+0.277, +0.394] | +0.409 [+0.368, +0.446] |
| 2123 even | +0.332 [+0.237, +0.417] | +0.421 [+0.374, +0.475] |
| 2123 sunny | +0.333 [+0.277, +0.394] | +0.392 [+0.326, +0.435] |
