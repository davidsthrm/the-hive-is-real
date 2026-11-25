# Level-1 mask scores - y26m_grey_l12_n40_s1_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y26m_grey_l12_n40_s1_val.json` ({"model": "y26m_grey_l12_n40_s1", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "3351aada30d6b30283c70d5c6defe5fd9d41dc0387a8c5430c0cfae4697b82af", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26m_grey_l12_n40_s1", "date": "2026-11-17T01:59:52", "model": "yolo26m-seg.pt", "variant": "y26m_grey", "subset": "n40", "dataset": "v1.2_round12_img2", "session": "session3_compare", "group": "A", "split": "split_v1", "n_train": 40, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 1}, "batch_requested": 4, "accumulate": 1, "epochs_run": 208, "best_fitness": 1.29224, "ultralytics_val_best": {"metrics/precision(B)": 0.9594623942744145, "metrics/recall(B)": 0.9756945331856679, "metrics/mAP50(B)": 0.9881370600424724, "metrics/mAP50-95(B)": 0.6823483553488573, "metrics/precision(M)": 0.9579194075931295, "metrics/recall(M)": 0.9707446808510638, "metrics/mAP50(M)": 0.9867733218581506, "metrics/mAP50-95(M)": 0.6088573386635086}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 15.4, "train_minutes": 42.1, "best_sha256": "3351aada30d6b30283c70d5c6defe5fd9d41dc0387a8c5430c0cfae4697b82af", "data_yaml_sha256": "8f092a022357d045eacd2738a1cdef911e2b581aad493493688eb765cde1caed"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.6864661574363708 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 208 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.982 [0.974, 0.986] | 0.647 [0.627, 0.666] |
| 2123 even | 6 (3) | 391 | 0.976 [0.968, 0.987] | 0.665 [0.641, 0.689] |
| 2123 sunny | 6 (3) | 349 | 0.987 [0.978, 0.995] | 0.628 [0.596, 0.656] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.962 [0.948, 0.974] | 0.962 [0.950, 0.975] | 0.962 [0.951, 0.973] | 712 / 28 / 28 | 0.85 (0.74) |
| 2123 even | 0.964 [0.945, 0.976] | 0.964 [0.947, 0.984] | 0.964 [0.950, 0.978] | 377 / 14 / 14 | 0.85 (0.76) |
| 2123 sunny | 0.960 [0.939, 0.980] | 0.960 [0.942, 0.981] | 0.960 [0.944, 0.977] | 335 / 14 / 14 | 0.84 (0.73) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +0.5 [-2.0, +1.0] | 1.5 [1.0, 2.0] | 3 |
| 2123 even | 64 | +1.0 [-2.5, +1.5] | 1.5 [1.0, 2.5] | 3 |
| 2123 sunny | 57 | -0.5 [-2.0, +1.5] | 1.5 [0.5, 2.0] | 2 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.976, 0.985] | [0.954, 0.972] |
| 2123 even | 3 | [0.968, 0.986] | [0.957, 0.973] |
| 2123 sunny | 3 | [0.979, 0.994] | [0.947, 0.981] |

## Paired difference: y26m_grey_l12_n40_s1_val minus y26s_l12_n40_s1_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

F1, precision and recall: each model at its own best-F1 point (B: confidence >= 0.625).

| subgroup | AP50 difference | AP50:95 difference | F1 difference | precision difference | recall difference |
|---|---|---|---|---|---|
| 2123 all | +0.005 [-0.004, +0.016] | +0.010 [-0.001, +0.020] | +0.003 [-0.005, +0.013] | +0.004 [-0.007, +0.015] | +0.003 [-0.011, +0.016] |
| 2123 even | +0.003 [-0.011, +0.014] | +0.010 [-0.001, +0.021] | +0.000 [-0.014, +0.015] | +0.000 [-0.018, +0.017] | +0.000 [-0.011, +0.013] |
| 2123 sunny | +0.010 [-0.001, +0.023] | +0.007 [-0.012, +0.025] | +0.007 [-0.003, +0.019] | +0.008 [-0.005, +0.023] | +0.006 [-0.017, +0.032] |
