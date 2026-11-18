# Level-1 mask scores - y26s_det_ext_l12_n40_s0_vs_box_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y26s_det_ext_l12_n40_s0_val.json` ({"model": "y26s_det_ext_l12_n40_s0", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "d92d00d85f869b1aadcff34966c18d5117228ded3b0fea10cf08a2ab17962085", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_det_ext_l12_n40_s0", "date": "2026-11-17T23:55:21", "model": "yolo26s.pt", "variant": "y26s_det_ext", "stage": "stage 2 (n40 after stage 1)", "task": "det", "subset": "n40", "dataset": "v1.2_round12_img2_boxes", "init_weights_sha256": "57929d91b33236db8f46c77941f05793d4c08e1293aed325b5a424c37c8549b5", "session": "session4_external", "group": "D", "split": "split_v1", "n_train": 40, "n_val": 12, "external": {"name": "external_v6", "frames": 6644, "boxes": 54814, "masks": 54814, "labels": "original boxes", "licence": "CC BY 4.0"}, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 0}, "batch_requested": 4, "epochs_run": 148, "best_fitness": 0.69203, "ultralytics_val_best": {"metrics/precision(B)": 0.9594751968887069, "metrics/recall(B)": 0.9760155101910422, "metrics/mAP50(B)": 0.9886389308427803, "metrics/mAP50-95(B)": 0.69224592813783}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 4.3, "train_minutes": 7.6, "best_sha256": "d92d00d85f869b1aadcff34966c18d5117228ded3b0fea10cf08a2ab17962085", "data_yaml_sha256": "f606069f01bd3bfc491c7e0d33ccf86b4a529d44ff5ac044de2f407fe14e1423"}}). Labels: `data/converted/v1.2_round12_img2_boxes/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.525668740272522 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 271 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.979 [0.973, 0.986] | 0.634 [0.616, 0.653] |
| 2123 even | 6 (3) | 391 | 0.982 [0.970, 0.994] | 0.612 [0.585, 0.645] |
| 2123 sunny | 6 (3) | 349 | 0.975 [0.965, 0.991] | 0.660 [0.644, 0.681] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.940 [0.925, 0.954] | 0.966 [0.954, 0.980] | 0.953 [0.942, 0.964] | 715 / 46 / 25 | 0.84 (0.72) |
| 2123 even | 0.953 [0.938, 0.968] | 0.974 [0.963, 0.987] | 0.963 [0.957, 0.970] | 381 / 19 / 10 | 0.83 (0.70) |
| 2123 sunny | 0.925 [0.903, 0.951] | 0.957 [0.936, 0.981] | 0.941 [0.922, 0.965] | 334 / 27 / 15 | 0.86 (0.72) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +2.0 [+1.0, +3.0] | 2.0 [1.0, 3.0] | 4 |
| 2123 even | 64 | +2.0 [-0.5, +3.5] | 2.5 [1.0, 3.5] | 4 |
| 2123 sunny | 57 | +2.0 [+0.0, +3.5] | 2.0 [1.0, 3.5] | 4 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.975, 0.985] | [0.945, 0.965] |
| 2123 even | 3 | [0.982, 0.992] | [0.961, 0.966] |
| 2123 sunny | 3 | [0.969, 0.996] | [0.926, 0.968] |

## Paired difference: y26s_det_ext_l12_n40_s0_vs_box_val minus y26s_box_l12_n40_s0_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

| subgroup | AP50 difference | AP50:95 difference |
|---|---|---|
| 2123 all | +0.009 [-0.002, +0.013] | +0.015 [+0.006, +0.024] |
| 2123 even | +0.011 [+0.002, +0.021] | +0.018 [+0.008, +0.030] |
| 2123 sunny | -0.001 [-0.009, +0.012] | +0.006 [-0.008, +0.022] |
