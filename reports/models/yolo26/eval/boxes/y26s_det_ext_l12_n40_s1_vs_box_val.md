# Level-1 mask scores - y26s_det_ext_l12_n40_s1_vs_box_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y26s_det_ext_l12_n40_s1_val.json` ({"model": "y26s_det_ext_l12_n40_s1", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "81d0ba99f3e934537e96c273d16cadd16f000b7afe1b160e5b73a8ffbcf9e570", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_det_ext_l12_n40_s1", "date": "2026-11-18T00:02:08", "model": "yolo26s.pt", "variant": "y26s_det_ext", "stage": "stage 2 (n40 after stage 1)", "task": "det", "subset": "n40", "dataset": "v1.2_round12_img2_boxes", "init_weights_sha256": "57929d91b33236db8f46c77941f05793d4c08e1293aed325b5a424c37c8549b5", "session": "session4_external", "group": "D", "split": "split_v1", "n_train": 40, "n_val": 12, "external": {"name": "external_v6", "frames": 6644, "boxes": 54814, "masks": 54814, "labels": "original boxes", "licence": "CC BY 4.0"}, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 1}, "batch_requested": 4, "epochs_run": 131, "best_fitness": 0.70211, "ultralytics_val_best": {"metrics/precision(B)": 0.9433143638005717, "metrics/recall(B)": 0.9736847885119162, "metrics/mAP50(B)": 0.9854726417051846, "metrics/mAP50-95(B)": 0.7023155390406087}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 4.3, "train_minutes": 6.8, "best_sha256": "81d0ba99f3e934537e96c273d16cadd16f000b7afe1b160e5b73a8ffbcf9e570", "data_yaml_sha256": "f606069f01bd3bfc491c7e0d33ccf86b4a529d44ff5ac044de2f407fe14e1423"}}). Labels: `data/converted/v1.2_round12_img2_boxes/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.5054899454116821 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 270 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.978 [0.970, 0.984] | 0.671 [0.654, 0.690] |
| 2123 even | 6 (3) | 391 | 0.975 [0.958, 0.988] | 0.668 [0.641, 0.696] |
| 2123 sunny | 6 (3) | 349 | 0.984 [0.982, 0.988] | 0.679 [0.662, 0.705] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.939 [0.914, 0.959] | 0.972 [0.961, 0.981] | 0.955 [0.938, 0.969] | 719 / 47 / 21 | 0.86 (0.72) |
| 2123 even | 0.948 [0.907, 0.973] | 0.974 [0.963, 0.987] | 0.961 [0.934, 0.979] | 381 / 21 / 10 | 0.86 (0.72) |
| 2123 sunny | 0.929 [0.905, 0.954] | 0.968 [0.952, 0.983] | 0.948 [0.929, 0.967] | 338 / 26 / 11 | 0.87 (0.72) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +1.5 [+1.0, +3.0] | 1.5 [1.0, 3.0] | 7 |
| 2123 even | 64 | +1.0 [+0.0, +4.5] | 1.0 [1.0, 4.5] | 7 |
| 2123 sunny | 57 | +2.5 [+0.5, +3.5] | 2.5 [0.5, 3.5] | 4 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.974, 0.981] | [0.946, 0.963] |
| 2123 even | 3 | [0.971, 0.982] | [0.943, 0.969] |
| 2123 sunny | 3 | [0.983, 0.988] | [0.936, 0.963] |

## Paired difference: y26s_det_ext_l12_n40_s1_vs_box_val minus y26s_box_l12_n40_s1_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

| subgroup | AP50 difference | AP50:95 difference |
|---|---|---|
| 2123 all | +0.002 [-0.004, +0.008] | +0.024 [+0.015, +0.033] |
| 2123 even | -0.003 [-0.015, +0.008] | +0.035 [+0.021, +0.044] |
| 2123 sunny | +0.011 [+0.004, +0.016] | +0.011 [-0.003, +0.026] |
