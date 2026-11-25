# Level-1 mask scores - y26s_box_l12_n40_s0_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y26s_box_l12_n40_s0_val.json` ({"model": "y26s_box_l12_n40_s0", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "e899bd59748c7940176cae23a48c95bb032a2fb314bb06858cb68c301e6a9afb", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_box_l12_n40_s0", "date": "2026-11-17T23:24:44", "model": "yolo26s.pt", "variant": "y26s_box", "stage": "n40 only", "task": "det", "subset": "n40", "dataset": "v1.2_round12_img2_boxes", "init_weights_sha256": null, "session": "session4_external", "group": "D", "split": "split_v1", "n_train": 40, "n_val": 12, "external": null, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 0}, "batch_requested": 4, "epochs_run": 169, "best_fitness": 0.68257, "ultralytics_val_best": {"metrics/precision(B)": 0.9450824650672546, "metrics/recall(B)": 0.976063829787234, "metrics/mAP50(B)": 0.985994469239789, "metrics/mAP50-95(B)": 0.682242010955622}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 4.3, "train_minutes": 9.2, "best_sha256": "e899bd59748c7940176cae23a48c95bb032a2fb314bb06858cb68c301e6a9afb", "data_yaml_sha256": "f606069f01bd3bfc491c7e0d33ccf86b4a529d44ff5ac044de2f407fe14e1423"}}). Labels: `data/converted/v1.2_round12_img2_boxes/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.5126397609710693 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 273 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.971 [0.965, 0.983] | 0.619 [0.600, 0.639] |
| 2123 even | 6 (3) | 391 | 0.971 [0.956, 0.986] | 0.594 [0.567, 0.625] |
| 2123 sunny | 6 (3) | 349 | 0.976 [0.965, 0.986] | 0.654 [0.633, 0.679] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.936 [0.922, 0.949] | 0.969 [0.959, 0.979] | 0.952 [0.941, 0.962] | 717 / 49 / 23 | 0.84 (0.69) |
| 2123 even | 0.948 [0.929, 0.963] | 0.969 [0.956, 0.984] | 0.958 [0.943, 0.971] | 379 / 21 / 12 | 0.82 (0.69) |
| 2123 sunny | 0.923 [0.903, 0.944] | 0.968 [0.951, 0.983] | 0.945 [0.928, 0.961] | 338 / 28 / 11 | 0.85 (0.71) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +2.0 [+1.5, +3.0] | 2.0 [1.5, 3.0] | 4 |
| 2123 even | 64 | +2.0 [+0.5, +2.5] | 2.0 [1.5, 2.5] | 3 |
| 2123 sunny | 57 | +3.0 [+1.0, +3.5] | 3.0 [1.0, 3.5] | 4 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.968, 0.980] | [0.948, 0.958] |
| 2123 even | 3 | [0.969, 0.975] | [0.955, 0.961] |
| 2123 sunny | 3 | [0.969, 0.990] | [0.938, 0.959] |

## Paired difference: y26s_box_l12_n40_s0_val minus y26s_l12_n40_s0_asbox_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

| subgroup | AP50 difference | AP50:95 difference |
|---|---|---|
| 2123 all | -0.006 [-0.014, +0.016] | +0.025 [+0.008, +0.041] |
| 2123 even | +0.000 [-0.021, +0.022] | +0.018 [-0.011, +0.040] |
| 2123 sunny | +0.000 [-0.015, +0.018] | +0.033 [+0.009, +0.051] |
