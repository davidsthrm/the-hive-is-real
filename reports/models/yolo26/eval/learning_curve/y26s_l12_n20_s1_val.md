# Level-1 mask scores - y26s_l12_n20_s1_val on val

Written by `scripts/22_eval_masks.py` on 16.11.2026. Predictions: `data/predictions/y26s_l12_n20_s1_val.json` ({"model": "y26s_l12_n20_s1", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "56888ded21dd386d87823759e125908276d5c0d918f7c46a835051abeff16896", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_l12_n20_s1", "date": "2026-11-16T12:34:16", "model": "yolo26s-seg.pt", "variant": "grey", "subset": "n20", "dataset": "v1.2_round12_img2", "train_list_sha256": "3bf6a1f1233f25cefee12b0b064d5c2031cdc3b93e82dae5e56dd23d46110670", "split": "split_v1", "n_train": 20, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 1}, "batch_requested": 4, "accumulate": 1, "epochs_run": 260, "best_fitness": 1.2893, "ultralytics_val_best": {"metrics/precision(B)": 0.9430321716742986, "metrics/recall(B)": 0.9601063829787234, "metrics/mAP50(B)": 0.9789093067780062, "metrics/mAP50-95(B)": 0.675144592116415, "metrics/precision(M)": 0.9487095227926936, "metrics/recall(M)": 0.961436170212766, "metrics/mAP50(M)": 0.9851263212231147, "metrics/mAP50-95(M)": 0.6137262215738173}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 11.4, "train_minutes": 23.7, "best_sha256": "56888ded21dd386d87823759e125908276d5c0d918f7c46a835051abeff16896", "data_yaml_sha256": "f0534cb5a6d6d71dd3acbbceafe836a64a84516a6d3abfbb2e57d10a11b9c4fe"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.5750143527984619 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 252 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.972 [0.969, 0.983] | 0.636 [0.618, 0.655] |
| 2123 even | 6 (3) | 391 | 0.983 [0.977, 0.992] | 0.658 [0.630, 0.688] |
| 2123 sunny | 6 (3) | 349 | 0.967 [0.955, 0.980] | 0.615 [0.593, 0.633] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.946 [0.932, 0.960] | 0.972 [0.963, 0.980] | 0.959 [0.949, 0.968] | 719 / 41 / 21 | 0.84 (0.72) |
| 2123 even | 0.948 [0.930, 0.965] | 0.980 [0.966, 0.992] | 0.964 [0.953, 0.974] | 383 / 21 / 8 | 0.85 (0.73) |
| 2123 sunny | 0.944 [0.922, 0.966] | 0.963 [0.954, 0.972] | 0.953 [0.940, 0.967] | 336 / 20 / 13 | 0.84 (0.72) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +1.5 [+0.0, +3.0] | 1.5 [1.0, 3.0] | 5 |
| 2123 even | 64 | +2.0 [+0.5, +4.5] | 2.0 [0.5, 4.5] | 5 |
| 2123 sunny | 57 | +1.0 [-1.0, +3.0] | 1.5 [0.5, 3.0] | 3 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.969, 0.983] | [0.950, 0.967] |
| 2123 even | 3 | [0.982, 0.990] | [0.951, 0.977] |
| 2123 sunny | 3 | [0.953, 0.992] | [0.944, 0.972] |

## Paired difference: y26s_l12_n20_s1_val minus baseline_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

| subgroup | AP50 difference | AP50:95 difference |
|---|---|---|
| 2123 all | +0.330 [+0.275, +0.393] | +0.400 [+0.360, +0.434] |
| 2123 even | +0.331 [+0.238, +0.414] | +0.412 [+0.366, +0.463] |
| 2123 sunny | +0.333 [+0.276, +0.399] | +0.385 [+0.321, +0.424] |
