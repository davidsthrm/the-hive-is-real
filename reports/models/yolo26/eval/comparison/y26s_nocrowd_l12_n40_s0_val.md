# Level-1 mask scores - y26s_nocrowd_l12_n40_s0_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y26s_nocrowd_l12_n40_s0_val.json` ({"model": "y26s_nocrowd_l12_n40_s0", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "6475063f8c36063cd7266f1398ddeec87ed23edfca90d6048f145157fcea466d", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_nocrowd_l12_n40_s0", "date": "2026-11-16T23:35:57", "model": "yolo26s-seg.pt", "variant": "y26s_nocrowd", "subset": "n40", "dataset": "v1.2_round12_img2_nocrowd", "session": "session3_compare", "group": "B", "split": "split_v1", "n_train": 40, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 0}, "batch_requested": 4, "accumulate": 1, "epochs_run": 175, "best_fitness": 1.23228, "ultralytics_val_best": {"metrics/precision(B)": 0.8791171305329377, "metrics/recall(B)": 0.9284007411666987, "metrics/mAP50(B)": 0.9586936078774206, "metrics/mAP50-95(B)": 0.6483704294209294, "metrics/precision(M)": 0.8803763270898863, "metrics/recall(M)": 0.9297305284007412, "metrics/mAP50(M)": 0.9621183688337271, "metrics/mAP50-95(M)": 0.5833399771832637}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 11.7, "train_minutes": 27.0, "best_sha256": "6475063f8c36063cd7266f1398ddeec87ed23edfca90d6048f145157fcea466d", "data_yaml_sha256": "ee77e43202eee5353e6c598c0bf9e6353370ba99580fb6a6541dfe3dc734e9bf"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.3606823682785034 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 105 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.980 [0.968, 0.985] | 0.645 [0.628, 0.663] |
| 2123 even | 6 (3) | 391 | 0.982 [0.968, 0.994] | 0.662 [0.635, 0.688] |
| 2123 sunny | 6 (3) | 349 | 0.971 [0.960, 0.986] | 0.627 [0.606, 0.648] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.952 [0.937, 0.965] | 0.964 [0.945, 0.979] | 0.958 [0.944, 0.970] | 713 / 36 / 27 | 0.84 (0.73) |
| 2123 even | 0.957 [0.937, 0.976] | 0.977 [0.964, 0.992] | 0.967 [0.951, 0.982] | 382 / 17 / 9 | 0.84 (0.75) |
| 2123 sunny | 0.946 [0.924, 0.963] | 0.948 [0.913, 0.976] | 0.947 [0.929, 0.967] | 331 / 19 / 18 | 0.84 (0.73) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +1.0 [+0.5, +1.5] | 1.0 [1.0, 2.5] | 6 |
| 2123 even | 64 | +1.0 [+0.0, +3.0] | 1.0 [1.0, 3.0] | 3 |
| 2123 sunny | 57 | +1.0 [-3.0, +1.5] | 1.0 [0.5, 4.0] | 6 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.970, 0.985] | [0.948, 0.969] |
| 2123 even | 3 | [0.969, 0.996] | [0.958, 0.983] |
| 2123 sunny | 3 | [0.966, 0.996] | [0.932, 0.972] |

## Paired difference: y26s_nocrowd_l12_n40_s0_val minus y26s_l12_n40_s0_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

F1, precision and recall: each model at its own best-F1 point (B: confidence >= 0.559).

| subgroup | AP50 difference | AP50:95 difference | F1 difference | precision difference | recall difference |
|---|---|---|---|---|---|
| 2123 all | -0.003 [-0.014, +0.000] | -0.003 [-0.007, +0.003] | +0.000 [-0.012, +0.012] | +0.006 [-0.012, +0.026] | -0.005 [-0.018, +0.007] |
| 2123 even | -0.004 [-0.017, +0.002] | +0.000 [-0.007, +0.005] | -0.004 [-0.022, +0.011] | -0.005 [-0.024, +0.010] | -0.003 [-0.023, +0.014] |
| 2123 sunny | -0.010 [-0.019, +0.001] | -0.005 [-0.008, +0.001] | +0.005 [-0.012, +0.022] | +0.018 [-0.016, +0.061] | -0.009 [-0.023, +0.011] |
