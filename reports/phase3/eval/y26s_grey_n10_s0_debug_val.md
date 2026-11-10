# Level-1 mask scores - y26s_grey_n10_s0_debug_val on val

Written by `scripts/22_eval_masks.py` on 10.11.2026. Predictions: `data/predictions/y26s_grey_n10_s0_debug_val.json` ({"model": "y26s_grey_n10_s0_debug", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "c44b07d2a56228887d65d0819fcea33a360b7fd3c79a05109b11d16517a44cfe", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_grey_n10_s0_debug", "date": "2026-11-10T19:58:18", "model": "yolo26s-seg.pt", "variant": "grey", "dataset": "v1.1_round1_reviewed_img2", "split": "split_v1", "n_train": 10, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 2, "patience": 2, "batch": 2, "nbs": 2, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 2, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": false, "plots": true, "val": true, "workers": 0, "device": "cpu", "seed": 0}, "epochs_run": 2, "best_fitness": 0.38597, "ultralytics_val_best": {"metrics/precision(B)": 0.5032966750982887, "metrics/recall(B)": 0.796812749003984, "metrics/mAP50(B)": 0.7228573442385127, "metrics/mAP50-95(B)": 0.38275187516921194, "metrics/precision(M)": 0.040518860993094846, "metrics/recall(M)": 0.06108897742363878, "metrics/mAP50(M)": 0.011218255403218523, "metrics/mAP50-95(M)": 0.002197486754233227}, "ultralytics": "8.4.208", "torch": "2.14.1", "cuda": null, "gpu": "arm", "train_minutes": 0.8, "best_sha256": "c44b07d2a56228887d65d0819fcea33a360b7fd3c79a05109b11d16517a44cfe", "data_yaml_sha256": "18f93ae757bd0017adde6e7dc42e15be8faa7758af5f767a362aa1d2950de918"}}). Labels: `data/converted/v1.1_round1_reviewed_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.9455664753913879 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 58 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 2123 even | 6 (3) | 391 | 0.000 [0.000, 0.001] | 0.000 [0.000, 0.000] |
| 2123 sunny | 6 (3) | 349 | 0.000 [0.000, 0.001] | 0.000 [0.000, 0.000] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.013 [0.006, 0.021] | 0.008 [0.004, 0.013] | 0.010 [0.005, 0.016] | 6 / 449 / 734 | 0.55 (0.53) |
| 2123 even | 0.013 [0.004, 0.023] | 0.008 [0.002, 0.013] | 0.010 [0.003, 0.017] | 3 / 231 / 388 | 0.56 (0.54) |
| 2123 sunny | 0.014 [0.004, 0.025] | 0.009 [0.003, 0.015] | 0.011 [0.003, 0.019] | 3 / 218 / 346 | 0.55 (0.53) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -29.0 [-30.5, -25.0] | 29.0 [25.0, 30.5] | 40 |
| 2123 even | 64 | -27.5 [-37.0, -25.0] | 27.5 [25.0, 37.0] | 40 |
| 2123 sunny | 57 | -29.5 [-30.5, -19.0] | 29.5 [19.0, 30.5] | 31 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.000, 0.000] | [0.005, 0.016] |
| 2123 even | 3 | [0.000, 0.000] | [0.009, 0.011] |
| 2123 sunny | 3 | [0.000, 0.001] | [0.000, 0.023] |
