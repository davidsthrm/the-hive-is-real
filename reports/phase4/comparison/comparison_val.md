# Detector comparison on val (decision 64)

Written by `scripts/35_compare_detectors.py`. All runs: 40 train frames (n40), labels v1.2, split v1, 2 seeds, same recipe as detector v1 (decision 54) unless the variant changes it; trained on Kaggle (T4, session 3), scored on the Mac with `scripts/22_eval_masks.py` on the 12 val frames (740 bees, 2123). Positive class = bee. Values: score [95 % bootstrap interval over frames]; difference = variant minus detector v1 of the same seed, on the same resampled frames.

Seed spread of detector v1 (|seed 0 - seed 1|): AP50 0.006, AP50:95 0.010, F1 0.002. A difference counts only if its interval excludes 0 in both seeds and it is larger than this spread (S.44).

| variant | seed | AP50 | AP50 − v1 | AP50:95 | AP50:95 − v1 | F1 (best-F1 point) | P / R | train min (epochs) |
|---|---|---|---|---|---|---|---|---|
| **YOLO26s grey = detector v1** | 0 | 0.984 [0.980, 0.989] | – | 0.648 [0.626, 0.667] | – | 0.957 [0.943, 0.968] | 0.946 / 0.969 | 31.7 (207) |
| **YOLO26s grey = detector v1** | 1 | 0.977 [0.966, 0.984] | – | 0.637 [0.619, 0.655] | – | 0.959 [0.947, 0.970] | 0.958 / 0.959 | 40.9 (267) |
| YOLOv8s-seg | 0 | 0.977 [0.970, 0.983] | -0.007 [-0.015, -0.002] | 0.644 [0.625, 0.664] | -0.003 [-0.013, +0.008] | 0.951 [0.940, 0.963] | 0.935 / 0.968 | 12.8 (137) |
| YOLOv8s-seg | 1 | 0.976 [0.962, 0.983] | -0.002 [-0.016, +0.010] | 0.627 [0.610, 0.644] | -0.010 [-0.019, -0.003] | 0.944 [0.927, 0.958] | 0.930 / 0.958 | 13.0 (137) |
| YOLO11s-seg | 0 | 0.977 [0.965, 0.988] | -0.006 [-0.015, +0.002] | 0.618 [0.599, 0.636] | -0.030 [-0.043, -0.017] | 0.958 [0.946, 0.968] | 0.961 / 0.955 | 19.4 (205) |
| YOLO11s-seg | 1 | 0.978 [0.969, 0.985] | +0.001 [-0.008, +0.011] | 0.635 [0.620, 0.650] | -0.002 [-0.012, +0.007] | 0.957 [0.944, 0.969] | 0.944 / 0.972 | 22.8 (228) |
| YOLO26n-seg | 0 | 0.982 [0.970, 0.987] | -0.002 [-0.013, +0.001] | 0.629 [0.612, 0.647] | -0.019 [-0.026, -0.010] | 0.952 [0.939, 0.964] | 0.944 / 0.961 | 23.3 (180) |
| YOLO26n-seg | 1 | 0.980 [0.975, 0.987] | +0.003 [-0.002, +0.011] | 0.648 [0.637, 0.659] | +0.011 [-0.001, +0.021] | 0.950 [0.937, 0.962] | 0.943 / 0.958 | 18.8 (138) |
| YOLO26m-seg | 0 | 0.979 [0.972, 0.984] | -0.005 [-0.013, -0.001] | 0.640 [0.622, 0.660] | -0.008 [-0.018, +0.005] | 0.951 [0.940, 0.962] | 0.938 / 0.965 | 45.3 (223) |
| YOLO26m-seg | 1 | 0.982 [0.974, 0.986] | +0.005 [-0.004, +0.016] | 0.647 [0.627, 0.666] | +0.010 [-0.001, +0.020] | 0.962 [0.951, 0.973] | 0.962 / 0.962 | 42.1 (208) |
| YOLO26s crowd class | 0 | 0.980 [0.968, 0.985] | -0.004 [-0.013, -0.000] | 0.654 [0.640, 0.669] | +0.006 [-0.007, +0.020] | 0.946 [0.928, 0.963] | 0.958 / 0.934 | 25.7 (157) |
| YOLO26s crowd class | 1 | 0.980 [0.970, 0.986] | +0.002 [-0.007, +0.013] | 0.643 [0.626, 0.660] | +0.006 [-0.002, +0.014] | 0.954 [0.941, 0.967] | 0.963 / 0.946 | 33.1 (205) |
| YOLO26s crowds not marked | 0 | 0.980 [0.968, 0.985] | -0.003 [-0.014, +0.000] | 0.645 [0.628, 0.663] | -0.003 [-0.007, +0.003] | 0.958 [0.944, 0.970] | 0.952 / 0.964 | 27.0 (175) |
| YOLO26s crowds not marked | 1 | 0.980 [0.975, 0.985] | +0.003 [-0.004, +0.015] | 0.609 [0.596, 0.625] | -0.028 [-0.036, -0.019] | 0.951 [0.937, 0.964] | 0.953 / 0.949 | 22.5 (145) |
| YOLO26s no augmentation | 0 | 0.977 [0.967, 0.984] | -0.007 [-0.015, -0.002] | 0.627 [0.610, 0.645] | -0.021 [-0.032, -0.009] | 0.961 [0.947, 0.972] | 0.962 / 0.959 | 16.3 (122) |
| YOLO26s no augmentation | 1 | 0.979 [0.966, 0.985] | +0.002 [-0.010, +0.012] | 0.617 [0.601, 0.635] | -0.020 [-0.031, -0.010] | 0.959 [0.945, 0.970] | 0.963 / 0.955 | 17.1 (130) |

## Verdict per variant (rule above)

| variant | tests | AP50 | AP50:95 |
|---|---|---|---|
| YOLOv8s-seg | older architecture, same recipe | no claim | no claim |
| YOLO11s-seg | previous architecture, same recipe | no claim | no claim |
| YOLO26n-seg | smaller model | no claim | no claim |
| YOLO26m-seg | larger model | no claim | no claim |
| YOLO26s crowd class | crowds as a 2nd class instead of greyed out | no claim | no claim |
| YOLO26s crowds not marked | no greying, no class: crowd pixels are background | no claim | no claim |
| YOLO26s no augmentation | mosaic, flips, HSV, scale, translate off | no claim | worse |

Level 1 leaves crowd regions out of the score (ignore regions), so the crowd variants can only show their effect outside crowds here; their effect on tracks next to crowds is a Level-3 question (tracker x detector grid).
