# Level-1 mask scores - y26s_l12_n40_s0 on test

Written by `scripts/22_eval_masks.py` on 25.11.2026. Predictions: `data/predictions/y26s_l12_n40_s0_test.json` ({"model": "y26s_l12_n40_s0", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "bb6e4d770ea173351d27837f54146b94c2ce1256baf35d8660521c2f775c912e", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_l12_n40_s0", "date": "2026-11-16T13:05:58", "model": "yolo26s-seg.pt", "variant": "grey", "subset": "n40", "dataset": "v1.2_round12_img2", "train_list_sha256": "02c873f170bf893c2ef2e61554c29a32fd444c07226efa14eda3791d54a67ce4", "split": "split_v1", "n_train": 40, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 0}, "batch_requested": 4, "accumulate": 1, "epochs_run": 207, "best_fitness": 1.27662, "ultralytics_val_best": {"metrics/precision(B)": 0.9496463914505269, "metrics/recall(B)": 0.9667553191489362, "metrics/mAP50(B)": 0.9862040871119953, "metrics/mAP50-95(B)": 0.6690434182188103, "metrics/precision(M)": 0.947228828734974, "metrics/recall(M)": 0.9786428627208769, "metrics/mAP50(M)": 0.989472887169628, "metrics/mAP50-95(M)": 0.6073873688723316}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 11.9, "train_minutes": 31.7, "best_sha256": "bb6e4d770ea173351d27837f54146b94c2ce1256baf35d8660521c2f775c912e", "data_yaml_sha256": "5b26432171f07869e0f602d568d18a300692914034a019358b0c438988517707"}}). Labels: `data/converted/v1.2_round12_img2/coco/test.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.5592458844184875 (given); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 533 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 20 (10) | 1313 | 0.983 [0.972, 0.986] | 0.641 [0.628, 0.655] |
| 2123 even | 10 (5) | 720 | 0.974 [0.961, 0.988] | 0.650 [0.636, 0.666] |
| 2123 sunny | 10 (5) | 593 | 0.985 [0.982, 0.991] | 0.631 [0.610, 0.652] |
| 2125 | 20 (20) | 606 | 0.974 [0.960, 0.982] | 0.601 [0.580, 0.623] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.954 [0.936, 0.969] | 0.971 [0.958, 0.982] | 0.962 [0.953, 0.971] | 1275 / 62 / 38 | 0.84 (0.73) |
| 2123 even | 0.954 [0.922, 0.980] | 0.961 [0.939, 0.983] | 0.958 [0.941, 0.973] | 692 / 33 / 28 | 0.84 (0.74) |
| 2123 sunny | 0.953 [0.941, 0.965] | 0.983 [0.977, 0.989] | 0.968 [0.962, 0.973] | 583 / 29 / 10 | 0.84 (0.72) |
| 2125 | 0.915 [0.898, 0.933] | 0.941 [0.920, 0.960] | 0.928 [0.912, 0.942] | 570 / 53 / 36 | 0.83 (0.69) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 66 | +1.0 [+0.0, +3.0] | 2.5 [1.5, 3.5] | 12 |
| 2123 even | 70 | +0.0 [-4.0, +5.0] | 3.0 [0.0, 6.0] | 12 |
| 2123 sunny | 59 | +2.5 [+0.0, +3.0] | 2.5 [0.5, 3.0] | 4 |
| 2125 | 30 | +0.5 [+0.0, +3.0] | 2.0 [0.0, 3.0] | 3 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 10 | [0.972, 0.987] | [0.951, 0.972] |
| 2123 even | 5 | [0.963, 0.988] | [0.937, 0.974] |
| 2123 sunny | 5 | [0.984, 0.987] | [0.962, 0.974] |
| 2125 | 20 | [0.961, 0.982] | [0.912, 0.942] |

## Gap between recordings (2123 all minus 2125)

AP50 +0.009 [-0.006, +0.023] (sequences resampled: [-0.005, +0.023]), F1 +0.035 [+0.018, +0.053] (sequences resampled: [+0.017, +0.054]). One unseen setup only: no claim about robustness in general.
