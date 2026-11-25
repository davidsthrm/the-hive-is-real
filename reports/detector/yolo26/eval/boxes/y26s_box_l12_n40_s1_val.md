# Level-1 mask scores - y26s_box_l12_n40_s1_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y26s_box_l12_n40_s1_val.json` ({"model": "y26s_box_l12_n40_s1", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "f756799d834580f8cbbd4b45807c4e8d8886f4a52b206703f3449f944e22c055", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_box_l12_n40_s1", "date": "2026-11-17T23:31:52", "model": "yolo26s.pt", "variant": "y26s_box", "stage": "n40 only", "task": "det", "subset": "n40", "dataset": "v1.2_round12_img2_boxes", "init_weights_sha256": null, "session": "session4_external", "group": "D", "split": "split_v1", "n_train": 40, "n_val": 12, "external": null, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 1}, "batch_requested": 4, "epochs_run": 137, "best_fitness": 0.69946, "ultralytics_val_best": {"metrics/precision(B)": 0.9509038245586307, "metrics/recall(B)": 0.9529563412542136, "metrics/mAP50(B)": 0.9836192937479269, "metrics/mAP50-95(B)": 0.6985710835657215}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 4.3, "train_minutes": 7.1, "best_sha256": "f756799d834580f8cbbd4b45807c4e8d8886f4a52b206703f3449f944e22c055", "data_yaml_sha256": "f606069f01bd3bfc491c7e0d33ccf86b4a529d44ff5ac044de2f407fe14e1423"}}). Labels: `data/converted/v1.2_round12_img2_boxes/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.38804322481155396 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 227 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.976 [0.970, 0.982] | 0.648 [0.627, 0.668] |
| 2123 even | 6 (3) | 391 | 0.978 [0.971, 0.987] | 0.632 [0.604, 0.659] |
| 2123 sunny | 6 (3) | 349 | 0.973 [0.966, 0.984] | 0.668 [0.642, 0.704] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.951 [0.932, 0.969] | 0.945 [0.927, 0.961] | 0.948 [0.933, 0.962] | 699 / 36 / 41 | 0.85 (0.72) |
| 2123 even | 0.953 [0.926, 0.979] | 0.944 [0.923, 0.965] | 0.949 [0.933, 0.965] | 369 / 18 / 22 | 0.84 (0.72) |
| 2123 sunny | 0.948 [0.928, 0.969] | 0.946 [0.916, 0.972] | 0.947 [0.923, 0.969] | 330 / 18 / 19 | 0.86 (0.72) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -1.0 [-1.5, +0.5] | 1.0 [1.0, 2.5] | 5 |
| 2123 even | 64 | -1.0 [-3.0, +3.0] | 1.5 [1.0, 4.5] | 5 |
| 2123 sunny | 57 | -1.0 [-1.5, +1.5] | 1.0 [0.5, 2.5] | 3 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.972, 0.979] | [0.943, 0.953] |
| 2123 even | 3 | [0.973, 0.987] | [0.939, 0.957] |
| 2123 sunny | 3 | [0.971, 0.985] | [0.941, 0.952] |

## Paired difference: y26s_box_l12_n40_s1_val minus y26s_l12_n40_s1_asbox_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

| subgroup | AP50 difference | AP50:95 difference |
|---|---|---|
| 2123 all | +0.007 [-0.004, +0.013] | +0.038 [+0.024, +0.051] |
| 2123 even | +0.008 [-0.003, +0.019] | +0.034 [+0.017, +0.046] |
| 2123 sunny | -0.002 [-0.008, +0.011] | +0.040 [+0.016, +0.064] |
