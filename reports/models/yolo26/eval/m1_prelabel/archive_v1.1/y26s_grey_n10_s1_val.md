# Level-1 mask scores - y26s_grey_n10_s1_val on val

Written by `scripts/22_eval_masks.py` on 11.11.2026. Predictions: `data/predictions/y26s_grey_n10_s1_val.json` ({"model": "y26s_grey_n10_s1", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "c455a1978d1071397627ae714a1600e0cc3681ad7847ec4cd5c0a85f0194b7ae", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_grey_n10_s1", "date": "2026-11-10T22:47:30", "model": "yolo26s-seg.pt", "variant": "grey", "dataset": "v1.1_round1_reviewed_img2", "split": "split_v1", "n_train": 10, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 1}, "batch_requested": 4, "accumulate": 1, "epochs_run": 250, "best_fitness": 1.28383, "ultralytics_val_best": {"metrics/precision(B)": 0.9626538033914709, "metrics/recall(B)": 0.9349269588313412, "metrics/mAP50(B)": 0.9703406618112163, "metrics/mAP50-95(B)": 0.6704787366473837, "metrics/precision(M)": 0.9535465400445519, "metrics/recall(M)": 0.9442231075697212, "metrics/mAP50(M)": 0.9743484054819612, "metrics/mAP50-95(M)": 0.613435300629951}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 10.9, "train_minutes": 15.1, "best_sha256": "c455a1978d1071397627ae714a1600e0cc3681ad7847ec4cd5c0a85f0194b7ae", "data_yaml_sha256": "18f93ae757bd0017adde6e7dc42e15be8faa7758af5f767a362aa1d2950de918"}}). Labels: `data/converted/v1.1_round1_reviewed_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.5212832689285278 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 212 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.966 [0.952, 0.980] | 0.643 [0.623, 0.663] |
| 2123 even | 6 (3) | 391 | 0.972 [0.952, 0.987] | 0.667 [0.636, 0.693] |
| 2123 sunny | 6 (3) | 349 | 0.953 [0.932, 0.978] | 0.617 [0.592, 0.646] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.959 [0.944, 0.973] | 0.927 [0.905, 0.948] | 0.943 [0.924, 0.959] | 686 / 29 / 54 | 0.85 (0.73) |
| 2123 even | 0.973 [0.963, 0.981] | 0.928 [0.900, 0.957] | 0.950 [0.934, 0.967] | 363 / 10 / 28 | 0.86 (0.75) |
| 2123 sunny | 0.944 [0.913, 0.970] | 0.926 [0.890, 0.957] | 0.935 [0.902, 0.963] | 323 / 19 / 26 | 0.85 (0.71) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -1.0 [-3.0, -0.5] | 1.0 [1.0, 3.0] | 6 |
| 2123 even | 64 | -2.5 [-5.5, +0.5] | 2.5 [0.5, 5.5] | 6 |
| 2123 sunny | 57 | -1.0 [-2.5, +0.0] | 1.0 [1.0, 2.5] | 3 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.954, 0.980] | [0.932, 0.955] |
| 2123 even | 3 | [0.949, 0.995] | [0.934, 0.966] |
| 2123 sunny | 3 | [0.941, 0.975] | [0.917, 0.953] |

## Paired difference: y26s_grey_n10_s1_val minus baseline_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

| subgroup | AP50 difference | AP50:95 difference |
|---|---|---|
| 2123 all | +0.322 [+0.263, +0.382] | +0.406 [+0.365, +0.441] |
| 2123 even | +0.320 [+0.229, +0.409] | +0.420 [+0.373, +0.472] |
| 2123 sunny | +0.314 [+0.260, +0.379] | +0.385 [+0.325, +0.422] |
