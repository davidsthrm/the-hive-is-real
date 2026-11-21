# Level-1 mask scores - y26m_grey_l12_n40_s0_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y26m_grey_l12_n40_s0_val.json` ({"model": "y26m_grey_l12_n40_s0", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "eeab123d62b7fece438ba234dddaeca5603256b0e858d627561814faf891019f", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26m_grey_l12_n40_s0", "date": "2026-11-17T00:23:10", "model": "yolo26m-seg.pt", "variant": "y26m_grey", "subset": "n40", "dataset": "v1.2_round12_img2", "session": "session3_compare", "group": "A", "split": "split_v1", "n_train": 40, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 0}, "batch_requested": 4, "accumulate": 1, "epochs_run": 223, "best_fitness": 1.28285, "ultralytics_val_best": {"metrics/precision(B)": 0.9501925360963623, "metrics/recall(B)": 0.9640132153430025, "metrics/mAP50(B)": 0.9866372246788518, "metrics/mAP50-95(B)": 0.677448989770288, "metrics/precision(M)": 0.9515032588306686, "metrics/recall(M)": 0.9653430025770452, "metrics/mAP50(M)": 0.9869475338993927, "metrics/mAP50-95(M)": 0.6046384720817752}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 15.4, "train_minutes": 45.3, "best_sha256": "eeab123d62b7fece438ba234dddaeca5603256b0e858d627561814faf891019f", "data_yaml_sha256": "8f092a022357d045eacd2738a1cdef911e2b581aad493493688eb765cde1caed"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.4843273460865021 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 295 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.979 [0.972, 0.984] | 0.640 [0.622, 0.660] |
| 2123 even | 6 (3) | 391 | 0.982 [0.971, 0.993] | 0.651 [0.632, 0.672] |
| 2123 sunny | 6 (3) | 349 | 0.975 [0.958, 0.994] | 0.629 [0.598, 0.663] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.938 [0.919, 0.957] | 0.965 [0.953, 0.976] | 0.951 [0.940, 0.962] | 714 / 47 / 26 | 0.84 (0.73) |
| 2123 even | 0.954 [0.926, 0.978] | 0.964 [0.947, 0.979] | 0.959 [0.946, 0.968] | 377 / 18 / 14 | 0.84 (0.74) |
| 2123 sunny | 0.921 [0.894, 0.949] | 0.966 [0.949, 0.982] | 0.943 [0.923, 0.961] | 337 / 29 / 12 | 0.85 (0.73) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +2.0 [+0.5, +3.5] | 2.5 [1.0, 4.5] | 5 |
| 2123 even | 64 | +1.5 [-2.5, +3.5] | 2.0 [0.5, 5.0] | 5 |
| 2123 sunny | 57 | +3.0 [+0.0, +4.5] | 3.0 [1.0, 4.5] | 5 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.978, 0.980] | [0.945, 0.958] |
| 2123 even | 3 | [0.982, 0.992] | [0.947, 0.969] |
| 2123 sunny | 3 | [0.972, 0.989] | [0.934, 0.950] |

## Paired difference: y26m_grey_l12_n40_s0_val minus y26s_l12_n40_s0_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

F1, precision and recall: each model at its own best-F1 point (B: confidence >= 0.559).

| subgroup | AP50 difference | AP50:95 difference | F1 difference | precision difference | recall difference |
|---|---|---|---|---|---|
| 2123 all | -0.005 [-0.013, -0.001] | -0.008 [-0.018, +0.005] | -0.006 [-0.015, +0.002] | -0.008 [-0.024, +0.007] | -0.004 [-0.012, +0.004] |
| 2123 even | -0.004 [-0.013, +0.006] | -0.011 [-0.022, +0.000] | -0.012 [-0.022, -0.004] | -0.008 [-0.028, +0.008] | -0.015 [-0.023, -0.008] |
| 2123 sunny | -0.006 [-0.024, +0.007] | -0.002 [-0.021, +0.017] | +0.000 [-0.015, +0.015] | -0.007 [-0.033, +0.018] | +0.009 [-0.006, +0.025] |
