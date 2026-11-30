# Level-1 mask scores - y26s_crowdclass_l12_n40_s1_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y26s_crowdclass_l12_n40_s1_val.json` ({"model": "y26s_crowdclass_l12_n40_s1", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "8bb8936e2507d180a11528fb785c9b789765695cde61c9150cbd2eca1b4fb656", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_crowdclass_l12_n40_s1", "date": "2026-11-17T00:25:22", "model": "yolo26s-seg.pt", "variant": "y26s_crowdclass", "subset": "n40", "dataset": "v1.2_round12_img2_crowdclass", "session": "session3_compare", "group": "B", "split": "split_v1", "n_train": 40, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 1}, "batch_requested": 4, "accumulate": 1, "epochs_run": 205, "best_fitness": 0.75846, "ultralytics_val_best": {"metrics/precision(B)": 0.7351961765985535, "metrics/recall(B)": 0.660220632304465, "metrics/mAP50(B)": 0.681846036436819, "metrics/mAP50-95(B)": 0.3965534334657103, "metrics/precision(M)": 0.7614923714829313, "metrics/recall(M)": 0.680682499250824, "metrics/mAP50(M)": 0.6912252353512398, "metrics/mAP50-95(M)": 0.36235543551605753}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 12.1, "train_minutes": 33.1, "best_sha256": "8bb8936e2507d180a11528fb785c9b789765695cde61c9150cbd2eca1b4fb656", "data_yaml_sha256": "6589b48a3e5bfa575a8c7323fb1a74eaedc4dd8076253156d8441d7e3f3ebd2c"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.35196059942245483 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 82 detections there count neither right nor wrong. Detections of other classes dropped: 734.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.980 [0.970, 0.986] | 0.643 [0.626, 0.660] |
| 2123 even | 6 (3) | 391 | 0.985 [0.982, 0.994] | 0.654 [0.631, 0.677] |
| 2123 sunny | 6 (3) | 349 | 0.971 [0.949, 0.994] | 0.631 [0.606, 0.657] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.963 [0.950, 0.976] | 0.946 [0.930, 0.961] | 0.954 [0.941, 0.967] | 700 / 27 / 40 | 0.84 (0.74) |
| 2123 even | 0.969 [0.963, 0.977] | 0.972 [0.957, 0.984] | 0.971 [0.963, 0.978] | 380 / 12 / 11 | 0.84 (0.75) |
| 2123 sunny | 0.955 [0.929, 0.982] | 0.917 [0.886, 0.942] | 0.936 [0.909, 0.960] | 320 / 15 / 29 | 0.84 (0.74) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -1.0 [-1.5, +0.0] | 1.5 [1.0, 2.0] | 5 |
| 2123 even | 64 | +1.0 [-1.0, +1.5] | 1.0 [1.0, 1.5] | 2 |
| 2123 sunny | 57 | -2.0 [-4.5, -1.5] | 2.0 [1.5, 4.5] | 5 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.973, 0.986] | [0.946, 0.966] |
| 2123 even | 3 | [0.981, 0.995] | [0.961, 0.977] |
| 2123 sunny | 3 | [0.962, 0.997] | [0.923, 0.962] |

## Paired difference: y26s_crowdclass_l12_n40_s1_val minus y26s_l12_n40_s1_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

F1, precision and recall: each model at its own best-F1 point (B: confidence >= 0.625).

| subgroup | AP50 difference | AP50:95 difference | F1 difference | precision difference | recall difference |
|---|---|---|---|---|---|
| 2123 all | +0.002 [-0.007, +0.013] | +0.006 [-0.002, +0.014] | -0.004 [-0.014, +0.006] | +0.005 [-0.005, +0.015] | -0.014 [-0.025, -0.001] |
| 2123 even | +0.011 [+0.003, +0.015] | -0.000 [-0.006, +0.007] | +0.006 [-0.006, +0.019] | +0.005 [-0.008, +0.018] | +0.008 [-0.008, +0.023] |
| 2123 sunny | -0.005 [-0.023, +0.017] | +0.010 [-0.005, +0.026] | -0.017 [-0.030, -0.002] | +0.004 [-0.011, +0.019] | -0.037 [-0.056, -0.018] |
