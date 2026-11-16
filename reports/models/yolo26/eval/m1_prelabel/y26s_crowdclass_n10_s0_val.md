# Level-1 mask scores - y26s_crowdclass_n10_s0_val on val

Written by `scripts/22_eval_masks.py` on 11.11.2026. Predictions: `data/predictions/y26s_crowdclass_n10_s0_val.json` ({"model": "y26s_crowdclass_n10_s0", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "77ba762489107b44fa38d53e00c2a83280c1bf9bc5e11b7dedf6e1577ea5c1fc", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_crowdclass_n10_s0", "date": "2026-11-10T23:02:49", "model": "yolo26s-seg.pt", "variant": "crowdclass", "dataset": "v1.1_round1_reviewed_img2_crowdclass", "split": "split_v1", "n_train": 10, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 0}, "batch_requested": 4, "accumulate": 1, "epochs_run": 242, "best_fitness": 0.80349, "ultralytics_val_best": {"metrics/precision(B)": 0.7215391571274951, "metrics/recall(B)": 0.6421529875834722, "metrics/mAP50(B)": 0.6545145141680343, "metrics/mAP50-95(B)": 0.40515800532725893, "metrics/precision(M)": 0.7367284736303623, "metrics/recall(M)": 0.6707494986647546, "metrics/mAP50(M)": 0.6841895670598981, "metrics/mAP50-95(M)": 0.3977835279165557}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 11.4, "train_minutes": 15.3, "best_sha256": "77ba762489107b44fa38d53e00c2a83280c1bf9bc5e11b7dedf6e1577ea5c1fc", "data_yaml_sha256": "aa19e2015adebe808c7e83e24d87ca8f18d036e3355ae1dee57b9629485fd4a1"}}). Labels: `data/converted/v1.1_round1_reviewed_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.2552796006202698 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 61 detections there count neither right nor wrong. Detections of other classes dropped: 803.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.952 [0.932, 0.966] | 0.634 [0.616, 0.651] |
| 2123 even | 6 (3) | 391 | 0.958 [0.940, 0.975] | 0.654 [0.632, 0.681] |
| 2123 sunny | 6 (3) | 349 | 0.940 [0.905, 0.965] | 0.611 [0.589, 0.634] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.940 [0.928, 0.953] | 0.915 [0.889, 0.940] | 0.927 [0.913, 0.940] | 677 / 43 / 63 | 0.85 (0.73) |
| 2123 even | 0.946 [0.926, 0.964] | 0.934 [0.910, 0.957] | 0.940 [0.929, 0.953] | 365 / 21 / 26 | 0.85 (0.74) |
| 2123 sunny | 0.934 [0.919, 0.953] | 0.894 [0.841, 0.937] | 0.914 [0.884, 0.934] | 312 / 22 / 37 | 0.85 (0.72) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -1.0 [-4.0, +1.5] | 3.0 [1.5, 4.0] | 9 |
| 2123 even | 64 | +0.5 [-4.0, +2.5] | 2.5 [0.5, 4.0] | 5 |
| 2123 sunny | 57 | -3.0 [-6.5, +2.0] | 4.0 [1.0, 6.5] | 9 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.935, 0.967] | [0.916, 0.940] |
| 2123 even | 3 | [0.936, 0.974] | [0.927, 0.951] |
| 2123 sunny | 3 | [0.916, 0.966] | [0.889, 0.936] |

## Paired difference: y26s_crowdclass_n10_s0_val minus baseline_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

| subgroup | AP50 difference | AP50:95 difference |
|---|---|---|
| 2123 all | +0.307 [+0.245, +0.369] | +0.397 [+0.355, +0.433] |
| 2123 even | +0.305 [+0.212, +0.395] | +0.408 [+0.360, +0.460] |
| 2123 sunny | +0.301 [+0.243, +0.379] | +0.379 [+0.317, +0.420] |
