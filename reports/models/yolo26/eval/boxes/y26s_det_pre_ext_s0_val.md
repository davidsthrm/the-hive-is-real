# Level-1 mask scores - y26s_det_pre_ext_s0_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y26s_det_pre_ext_s0_val.json` ({"model": "y26s_det_pre_ext_s0", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "57929d91b33236db8f46c77941f05793d4c08e1293aed325b5a424c37c8549b5", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_det_pre_ext_s0", "date": "2026-11-17T23:47:42", "model": "yolo26s.pt", "variant": "y26s_det_pre_ext", "stage": "stage 1 (external)", "task": "det", "subset": "external_v6", "dataset": "external_v6", "init_weights_sha256": null, "session": "session4_external", "group": "D", "split": "split_v1", "n_train": 6644, "n_val": 12, "external": {"name": "external_v6", "frames": 6644, "boxes": 54814, "masks": 54814, "labels": "original boxes", "licence": "CC BY 4.0"}, "train_args": {"imgsz": 1088, "epochs": 3, "patience": 0, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "rect": false, "mosaic": 0.5, "close_mosaic": 0, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": false, "val": true, "workers": 4, "device": 0, "seed": 0}, "batch_requested": 4, "epochs_run": 3, "best_fitness": 0.52775, "ultralytics_val_best": {"metrics/precision(B)": 0.9051058304271405, "metrics/recall(B)": 0.886968085106383, "metrics/mAP50(B)": 0.9523755932132315, "metrics/mAP50-95(B)": 0.5286936053488025}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 3.8, "train_minutes": 15.8, "best_sha256": "57929d91b33236db8f46c77941f05793d4c08e1293aed325b5a424c37c8549b5", "data_yaml_sha256": "765e7b911628f5712ad4c7a76b6fb1c5878df6909a093e035b59a0f23cbd7713", "note": "stage-1 weights = last.pt (fixed epoch budget); not scored, only the start of stage 2"}}). Labels: `data/converted/v1.2_round12_img2_boxes/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.2472125142812729 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 179 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.956 [0.950, 0.965] | 0.581 [0.565, 0.596] |
| 2123 even | 6 (3) | 391 | 0.960 [0.955, 0.969] | 0.596 [0.584, 0.613] |
| 2123 sunny | 6 (3) | 349 | 0.953 [0.938, 0.970] | 0.567 [0.538, 0.592] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.925 [0.907, 0.943] | 0.897 [0.874, 0.920] | 0.911 [0.894, 0.927] | 664 / 54 / 76 | 0.83 (0.68) |
| 2123 even | 0.928 [0.914, 0.943] | 0.893 [0.862, 0.926] | 0.910 [0.889, 0.934] | 349 / 27 / 42 | 0.84 (0.68) |
| 2123 sunny | 0.921 [0.883, 0.953] | 0.903 [0.869, 0.938] | 0.912 [0.883, 0.931] | 315 / 27 / 34 | 0.82 (0.68) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -2.5 [-4.0, +0.0] | 3.0 [1.0, 4.0] | 7 |
| 2123 even | 64 | -2.5 [-4.5, +0.0] | 2.5 [1.0, 4.5] | 6 |
| 2123 sunny | 57 | -2.5 [-5.5, +2.5] | 4.0 [1.0, 5.5] | 7 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.949, 0.965] | [0.894, 0.928] |
| 2123 even | 3 | [0.954, 0.973] | [0.876, 0.934] |
| 2123 sunny | 3 | [0.935, 0.968] | [0.893, 0.928] |
