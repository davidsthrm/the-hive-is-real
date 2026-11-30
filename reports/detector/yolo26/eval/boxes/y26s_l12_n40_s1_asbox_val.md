# Level-1 mask scores - y26s_l12_n40_s1_asbox_val on val

Written by `scripts/22_eval_masks.py` on 18.11.2026. Predictions: `data/predictions/y26s_l12_n40_s1_asbox_val.json` ({"model": "y26s_l12_n40_s1_asbox", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "01caac69ca3053ff0656a41c61f24a06c8508934bf05e5ee464f2c840607b901", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_l12_n40_s1", "date": "2026-11-16T13:46:52", "model": "yolo26s-seg.pt", "variant": "grey", "subset": "n40", "dataset": "v1.2_round12_img2", "train_list_sha256": "02c873f170bf893c2ef2e61554c29a32fd444c07226efa14eda3791d54a67ce4", "split": "split_v1", "n_train": 40, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 1}, "batch_requested": 4, "accumulate": 1, "epochs_run": 267, "best_fitness": 1.27801, "ultralytics_val_best": {"metrics/precision(B)": 0.9574408313003356, "metrics/recall(B)": 0.9601063829787234, "metrics/mAP50(B)": 0.9769611634424946, "metrics/mAP50-95(B)": 0.6738183505845741, "metrics/precision(M)": 0.9590977960534218, "metrics/recall(M)": 0.961436170212766, "metrics/mAP50(M)": 0.9768199509343454, "metrics/mAP50-95(M)": 0.6044555804026611}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 11.6, "train_minutes": 40.9, "best_sha256": "01caac69ca3053ff0656a41c61f24a06c8508934bf05e5ee464f2c840607b901", "data_yaml_sha256": "5b26432171f07869e0f602d568d18a300692914034a019358b0c438988517707"}}). Labels: `data/converted/v1.2_round12_img2_boxes/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.6488732695579529 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 221 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.969 [0.961, 0.982] | 0.609 [0.589, 0.631] |
| 2123 even | 6 (3) | 391 | 0.969 [0.955, 0.986] | 0.599 [0.566, 0.633] |
| 2123 sunny | 6 (3) | 349 | 0.976 [0.965, 0.984] | 0.629 [0.615, 0.654] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.958 [0.946, 0.969] | 0.953 [0.937, 0.968] | 0.955 [0.943, 0.967] | 705 / 31 / 35 | 0.84 (0.70) |
| 2123 even | 0.956 [0.940, 0.972] | 0.954 [0.934, 0.977] | 0.955 [0.939, 0.974] | 373 / 17 / 18 | 0.83 (0.70) |
| 2123 sunny | 0.960 [0.944, 0.974] | 0.951 [0.933, 0.971] | 0.955 [0.941, 0.971] | 332 / 14 / 17 | 0.85 (0.69) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | -1.0 [-1.5, +1.0] | 1.0 [1.0, 2.0] | 2 |
| 2123 even | 64 | +0.0 [-1.5, +1.5] | 1.0 [1.0, 2.0] | 2 |
| 2123 sunny | 57 | -1.0 [-2.0, +1.0] | 1.5 [0.5, 2.0] | 2 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.964, 0.981] | [0.951, 0.961] |
| 2123 even | 3 | [0.959, 0.983] | [0.947, 0.965] |
| 2123 sunny | 3 | [0.969, 0.988] | [0.954, 0.957] |
