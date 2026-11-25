# Level-1 mask scores - y26s_l12_n40_s0_val on val

Written by `scripts/22_eval_masks.py` on 16.11.2026. Predictions: `data/predictions/y26s_l12_n40_s0_val.json` ({"model": "y26s_l12_n40_s0", "script": "scripts/24_predict.py", "ultralytics": "8.4.208", "weights_sha256": "bb6e4d770ea173351d27837f54146b94c2ce1256baf35d8660521c2f775c912e", "images": "data/images_v2", "predict_args": {"imgsz": 1088, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "retina_masks": true, "agnostic_nms": false, "device": "cpu", "batch": 1, "verbose": false, "save": false}, "run_info": {"name": "y26s_l12_n40_s0", "date": "2026-11-16T13:05:58", "model": "yolo26s-seg.pt", "variant": "grey", "subset": "n40", "dataset": "v1.2_round12_img2", "train_list_sha256": "02c873f170bf893c2ef2e61554c29a32fd444c07226efa14eda3791d54a67ce4", "split": "split_v1", "n_train": 40, "n_val": 12, "train_args": {"imgsz": 1088, "epochs": 300, "patience": 100, "batch": 4, "nbs": 4, "optimizer": "AdamW", "lr0": 0.001, "deterministic": true, "mask_ratio": 4, "overlap_mask": true, "rect": false, "mosaic": 0.5, "close_mosaic": 10, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "fliplr": 0.5, "flipud": 0.0, "degrees": 0.0, "translate": 0.1, "scale": 0.5, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "conf": 0.001, "iou": 0.7, "max_det": 300, "nms": null, "cache": false, "amp": true, "plots": true, "val": true, "workers": 2, "device": 0, "seed": 0}, "batch_requested": 4, "accumulate": 1, "epochs_run": 207, "best_fitness": 1.27662, "ultralytics_val_best": {"metrics/precision(B)": 0.9496463914505269, "metrics/recall(B)": 0.9667553191489362, "metrics/mAP50(B)": 0.9862040871119953, "metrics/mAP50-95(B)": 0.6690434182188103, "metrics/precision(M)": 0.947228828734974, "metrics/recall(M)": 0.9786428627208769, "metrics/mAP50(M)": 0.989472887169628, "metrics/mAP50-95(M)": 0.6073873688723316}, "ultralytics": "8.4.208", "torch": "2.11.0+cu130", "cuda": "13.0", "gpu": "Tesla T4", "gpu_mem_peak_gb": 11.9, "train_minutes": 31.7, "best_sha256": "bb6e4d770ea173351d27837f54146b94c2ce1256baf35d8660521c2f775c912e", "data_yaml_sha256": "5b26432171f07869e0f602d568d18a300692914034a019358b0c438988517707"}}). Labels: `data/converted/v1.2_round12_img2/coco/val.json`.
Positive class = bee. Values are `score [95 % bootstrap interval]`: 2000 resamples of whole frames inside each light phase, seed 0. With only a few frames per phase such intervals come out somewhat too narrow.
Operating point: confidence >= 0.5592458844184875 (best F1 on these frames, so slightly optimistic here); a detection is right if its mask overlaps a labelled bee with IoU >= 0.5.
Ignore regions (bee_crowd, unsure): 275 detections there count neither right nor wrong.

## Detection quality

| subgroup | frames (sequences) | scored bees | AP50 | AP50:95 |
|---|---|---|---|---|
| 2123 all | 12 (6) | 740 | 0.984 [0.980, 0.989] | 0.648 [0.626, 0.667] |
| 2123 even | 6 (3) | 391 | 0.986 [0.978, 0.996] | 0.661 [0.633, 0.692] |
| 2123 sunny | 6 (3) | 349 | 0.981 [0.974, 0.992] | 0.631 [0.606, 0.655] |

## At the operating point

| subgroup | precision | recall | F1 | right / false alarms / missed | IoU of right masks: median (p10) |
|---|---|---|---|---|---|
| 2123 all | 0.946 [0.930, 0.959] | 0.969 [0.955, 0.982] | 0.957 [0.943, 0.968] | 717 / 41 / 23 | 0.84 (0.74) |
| 2123 even | 0.962 [0.949, 0.977] | 0.980 [0.967, 0.992] | 0.971 [0.963, 0.981] | 383 / 15 / 8 | 0.85 (0.74) |
| 2123 sunny | 0.928 [0.897, 0.949] | 0.957 [0.929, 0.979] | 0.942 [0.915, 0.961] | 334 / 26 / 15 | 0.84 (0.73) |

## Bees on the board per frame (mask centroid in the ROI, ignore regions left out)

| subgroup | labelled, median | error predicted - labelled, median | absolute error, median | absolute error, max |
|---|---|---|---|---|
| 2123 all | 62 | +2.0 [+1.0, +3.0] | 2.0 [1.5, 3.0] | 3 |
| 2123 even | 64 | +1.5 [-0.5, +3.0] | 2.0 [1.0, 3.0] | 3 |
| 2123 sunny | 57 | +2.5 [-0.5, +3.0] | 2.5 [1.5, 3.0] | 3 |

## Sensitivity: resampling whole sequences instead of frames

Frames of one sequence are 10 or 20 s apart and not independent. With only a few sequences per subgroup these intervals are coarse.

| subgroup | sequences | AP50 interval | F1 interval |
|---|---|---|---|
| 2123 all | 6 | [0.982, 0.986] | [0.945, 0.967] |
| 2123 even | 3 | [0.985, 0.994] | [0.965, 0.975] |
| 2123 sunny | 3 | [0.974, 0.994] | [0.916, 0.958] |

## Paired difference: y26s_l12_n40_s0_val minus baseline_val

Both scored on the same resampled frames. A difference counts only if its interval excludes 0 and it is larger than the spread between seeds (S.44).

| subgroup | AP50 difference | AP50:95 difference |
|---|---|---|
| 2123 all | +0.341 [+0.283, +0.403] | +0.411 [+0.368, +0.448] |
| 2123 even | +0.333 [+0.239, +0.416] | +0.415 [+0.367, +0.470] |
| 2123 sunny | +0.347 [+0.283, +0.418] | +0.402 [+0.335, +0.443] |
