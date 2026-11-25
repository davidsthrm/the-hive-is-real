# Level-1 mask scores - y26s_seg_pre_ext_s0_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y26s_seg_pre_ext_s0_val.json` ({"model": "y26s_seg_pre_ext_s0", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "a355a8e4e6c2dfe338323a6ef2e06f8958b19db5af103909e3c02de022f02392", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_seg_pre_ext_s0", "date": "2026-11-17T22:19:32", "model": "yolo26s-seg.pt", "variant": "y26s_seg_pre_ext", "stage": "stage 1 (external)", "task": "seg", "subset": "external_v6", "dataset": "external_v6", "init_weights_sha256": null, "session": "session4_external", "group": "C", "split": "split_v1", "n_train": 6644, "n_val": 12, "external": {"name": "external_v6", "frames": 6644, "boxes": 54814, "masks": 54814, "labels": "SAM 2.1-b masks", "licence": "CC BY 4.0"}, "train_args": {"imgsz": 1088, "epochs": 3, "patience": 0, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 0, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": false, "val": true, "workers": 4, "device": 0, "seed": 0}, "batch_requested": 4, "epochs_run": 3, "best_fitness": 1.08563, "ultralytics_val_best": {"metrics/precision(B)": 0.8897113363889677, "metrics/recall(B)": 0.8417553191489362, "metrics/mAP50(B)": 0.9393016299144444, "metrics/mAP50-95(B)": 0.5599456092815134, "metrics/precision(M)": 0.8974306086896566, "metrics/recall(M)": 0.8377178892840831, "metrics/mAP50(M)": 0.9409783355545843, "metrics/mAP50-95(M)": 0.5263193159388055}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 7.0, "train_minutes": 30.0, "best_sha256": "a355a8e4e6c2dfe338323a6ef2e06f8958b19db5af103909e3c02de022f02392", "data_yaml_sha256": "90187ea9b657e9ca32867fcd8a890435826f8f3a900c4f3d734763f22cd6ffe1", "note": "stage-1 weights = last.pt (fixed epoch budget); not scored, only the start of stage 2"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.1629786640405655 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 142 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.911 [0.895, 0.927] | 0.564 [0.548, 0.582] |
| 2123 even | 6 (3) | 391 | 0.897 [0.882, 0.917] | 0.569 [0.546, 0.598] |
| 2123 sunny | 6 (3) | 349 | 0.926 [0.901, 0.954] | 0.560 [0.543, 0.582] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.919 [0.905, 0.934] | 0.841 [0.807, 0.874] | 0.878 [0.862, 0.894] | 622 / 55 / 118 | 0.83 (0.70) |
| 2123 even | 0.938 [0.916, 0.961] | 0.813 [0.774, 0.856] | 0.871 [0.847, 0.897] | 318 / 21 / 73 | 0.83 (0.72) |
| 2123 sunny | 0.899 [0.880, 0.920] | 0.871 [0.819, 0.922] | 0.885 [0.865, 0.902] | 304 / 34 / 45 | 0.81 (0.69) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -4.5 [-10.0, -2.5] | 5.5 [3.0, 10.0] | 15 |
| 2123 even | 64 | -7.5 [-14.0, -3.5] | 7.5 [3.5, 14.0] | 15 |
| 2123 sunny | 57 | -0.5 [-9.0, +4.0] | 4.0 [1.5, 9.0] | 10 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.900, 0.922] | [0.866, 0.890] |
| 2123 even | 3 | [0.887, 0.914] | [0.848, 0.896] |
| 2123 sunny | 3 | [0.909, 0.949] | [0.876, 0.900] |
