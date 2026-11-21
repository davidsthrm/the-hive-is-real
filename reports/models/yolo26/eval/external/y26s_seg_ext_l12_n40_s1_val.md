# Level-1 mask scores - y26s_seg_ext_l12_n40_s1_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y26s_seg_ext_l12_n40_s1_val.json` ({"model": "y26s_seg_ext_l12_n40_s1", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "3fda7509c204f1298b1c17f8bea84129f6b9575d79b9c0366b5347c530d5b3b3", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_seg_ext_l12_n40_s1", "date": "2026-11-17T23:02:12", "model": "yolo26s-seg.pt", "variant": "y26s_seg_ext", "stage": "stage 2 (n40 after stage 1)", "task": "seg", "subset": "n40", "dataset": "v1.2_round12_img2", "init_weights_sha256": "a355a8e4e6c2dfe338323a6ef2e06f8958b19db5af103909e3c02de022f02392", "session": "session4_external", "group": "C", "split": "split_v1", "n_train": 40, "n_val": 12, "external": {"name": "external_v6", "frames": 6644, "boxes": 54814, "masks": 54814, "labels": "SAM 2.1-b masks", "licence": "CC BY 4.0"}, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 1}, "batch_requested": 4, "epochs_run": 137, "best_fitness": 1.30592, "ultralytics_val_best": {"metrics/precision(B)": 0.9591538726562244, "metrics/recall(B)": 0.9680132259919494, "metrics/mAP50(B)": 0.98783398617002, "metrics/mAP50-95(B)": 0.6847719670301682, "metrics/precision(M)": 0.9604714896673139, "metrics/recall(M)": 0.9693430132259919, "metrics/mAP50(M)": 0.9878150941865512, "metrics/mAP50-95(M)": 0.6214233440876602}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 11.4, "train_minutes": 21.4, "best_sha256": "3fda7509c204f1298b1c17f8bea84129f6b9575d79b9c0366b5347c530d5b3b3", "data_yaml_sha256": "5b26432171f07869e0f602d568d18a300692914034a019358b0c438988517707"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.5330971479415894 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 200 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.982 [0.976, 0.987] | 0.643 [0.627, 0.657] |
| 2123 even | 6 (3) | 391 | 0.986 [0.977, 0.996] | 0.662 [0.647, 0.682] |
| 2123 sunny | 6 (3) | 349 | 0.978 [0.965, 0.995] | 0.623 [0.595, 0.643] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.965 [0.954, 0.975] | 0.961 [0.946, 0.974] | 0.963 [0.953, 0.972] | 711 / 26 / 29 | 0.84 (0.73) |
| 2123 even | 0.974 [0.961, 0.987] | 0.962 [0.943, 0.979] | 0.968 [0.960, 0.978] | 376 / 10 / 15 | 0.84 (0.75) |
| 2123 sunny | 0.954 [0.941, 0.970] | 0.960 [0.937, 0.980] | 0.957 [0.941, 0.974] | 335 / 16 / 14 | 0.84 (0.72) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +0.5 [-1.5, +1.0] | 1.0 [1.0, 2.0] | 4 |
| 2123 even | 64 | +0.5 [-3.0, +1.0] | 1.0 [0.5, 3.0] | 4 |
| 2123 sunny | 57 | +0.5 [-2.0, +1.5] | 1.0 [0.5, 2.5] | 3 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.979, 0.984] | [0.956, 0.969] |
| 2123 even | 3 | [0.984, 0.996] | [0.960, 0.975] |
| 2123 sunny | 3 | [0.971, 0.990] | [0.943, 0.965] |

## Paired difference: y26s_seg_ext_l12_n40_s1_val minus y26s_l12_n40_s1_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

F1, precision and recall: each model at its own best-F1 point (B: confidence >= 0.625).

| subgroup | AP50 difference | AP50:95 difference | F1 difference | precision difference | recall difference |
|---|---|---|---|---|---|
| 2123 all | +0.005 [-0.002, +0.015] | +0.006 [-0.002, +0.014] | +0.004 [-0.003, +0.011] | +0.007 [+0.000, +0.011] | +0.001 [-0.011, +0.014] |
| 2123 even | +0.013 [-0.001, +0.016] | +0.008 [-0.001, +0.019] | +0.004 [-0.006, +0.012] | +0.010 [-0.000, +0.016] | -0.003 [-0.016, +0.010] |
| 2123 sunny | +0.001 [-0.011, +0.017] | +0.002 [-0.009, +0.012] | +0.004 [-0.006, +0.016] | +0.003 [-0.000, +0.009] | +0.006 [-0.016, +0.029] |
