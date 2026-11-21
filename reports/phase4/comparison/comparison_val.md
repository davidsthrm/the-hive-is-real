# Detector comparison on val (decision 64)

Written by `scripts/35_compare_detectors.py`. All runs: 40 train frames (n40), labels v1.2, split v1, 2 seeds, same recipe as detector v1 (decision 54) unless the variant changes it; trained on Kaggle (T4, session 3; external pretrain: session 4), scored on the Mac with `scripts/22_eval_masks.py` on the 12 val frames (740 bees, 2123). Positive class = bee. Values: score [95 % bootstrap interval over frames]; difference = variant minus detector v1 of the same seed, on the same resampled frames.

Seed spread of detector v1 (|seed 0 - seed 1|): AP50 0.006, AP50:95 0.010, F1 0.002. A difference counts only if its interval excludes 0 in both seeds and it is larger than this spread (S.44).

| variant | seed | AP50 | AP50 − v1 | AP50:95 | AP50:95 − v1 | F1 (best-F1 point) | P / R | train min (epochs) |
|---|---|---|---|---|---|---|---|---|
| **YOLO26s grey = detector v1** | 0 | 0.984 [0.980, 0.989] | – | 0.648 [0.626, 0.667] | – | 0.957 [0.943, 0.968] | 0.946 / 0.969 | 31.7 (207) |
| **YOLO26s grey = detector v1** | 1 | 0.977 [0.966, 0.984] | – | 0.637 [0.619, 0.655] | – | 0.959 [0.947, 0.970] | 0.958 / 0.959 | 40.9 (267) |
| YOLOv8s-seg | 0 | 0.977 [0.970, 0.983] | -0.007 [-0.015, -0.002] | 0.644 [0.625, 0.664] | -0.003 [-0.013, +0.008] | 0.951 [0.940, 0.963] | 0.935 / 0.968 | 12.8 (137) |
| YOLOv8s-seg | 1 | 0.976 [0.962, 0.983] | -0.002 [-0.016, +0.010] | 0.627 [0.610, 0.644] | -0.010 [-0.019, -0.003] | 0.944 [0.927, 0.958] | 0.930 / 0.958 | 13 (137) |
| YOLO11s-seg | 0 | 0.977 [0.965, 0.988] | -0.006 [-0.015, +0.002] | 0.618 [0.599, 0.636] | -0.030 [-0.043, -0.017] | 0.958 [0.946, 0.968] | 0.961 / 0.955 | 19.4 (205) |
| YOLO11s-seg | 1 | 0.978 [0.969, 0.985] | +0.001 [-0.008, +0.011] | 0.635 [0.620, 0.650] | -0.002 [-0.012, +0.007] | 0.957 [0.944, 0.969] | 0.944 / 0.972 | 22.8 (228) |
| YOLO26n-seg | 0 | 0.982 [0.970, 0.987] | -0.002 [-0.013, +0.001] | 0.629 [0.612, 0.647] | -0.019 [-0.026, -0.010] | 0.952 [0.939, 0.964] | 0.944 / 0.961 | 23.3 (180) |
| YOLO26n-seg | 1 | 0.980 [0.975, 0.987] | +0.003 [-0.002, +0.011] | 0.648 [0.637, 0.659] | +0.011 [-0.001, +0.021] | 0.950 [0.937, 0.962] | 0.943 / 0.958 | 18.8 (138) |
| YOLO26m-seg | 0 | 0.979 [0.972, 0.984] | -0.005 [-0.013, -0.001] | 0.640 [0.622, 0.660] | -0.008 [-0.018, +0.005] | 0.951 [0.940, 0.962] | 0.938 / 0.965 | 45.3 (223) |
| YOLO26m-seg | 1 | 0.982 [0.974, 0.986] | +0.005 [-0.004, +0.016] | 0.647 [0.627, 0.666] | +0.010 [-0.001, +0.020] | 0.962 [0.951, 0.973] | 0.962 / 0.962 | 42.1 (208) |
| YOLO26s crowd class | 0 | 0.980 [0.968, 0.985] | -0.004 [-0.013, -0.000] | 0.654 [0.640, 0.669] | +0.006 [-0.007, +0.020] | 0.946 [0.928, 0.963] | 0.958 / 0.934 | 25.7 (157) |
| YOLO26s crowd class | 1 | 0.980 [0.970, 0.986] | +0.002 [-0.007, +0.013] | 0.643 [0.626, 0.660] | +0.006 [-0.002, +0.014] | 0.954 [0.941, 0.967] | 0.963 / 0.946 | 33.1 (205) |
| YOLO26s crowds not marked | 0 | 0.980 [0.968, 0.985] | -0.003 [-0.014, +0.000] | 0.645 [0.628, 0.663] | -0.003 [-0.007, +0.003] | 0.958 [0.944, 0.970] | 0.952 / 0.964 | 27 (175) |
| YOLO26s crowds not marked | 1 | 0.980 [0.975, 0.985] | +0.003 [-0.004, +0.015] | 0.609 [0.596, 0.625] | -0.028 [-0.036, -0.019] | 0.951 [0.937, 0.964] | 0.953 / 0.949 | 22.5 (145) |
| YOLO26s no augmentation | 0 | 0.977 [0.967, 0.984] | -0.007 [-0.015, -0.002] | 0.627 [0.610, 0.645] | -0.021 [-0.032, -0.009] | 0.961 [0.947, 0.972] | 0.962 / 0.959 | 16.3 (122) |
| YOLO26s no augmentation | 1 | 0.979 [0.966, 0.985] | +0.002 [-0.010, +0.012] | 0.617 [0.601, 0.635] | -0.020 [-0.031, -0.010] | 0.959 [0.945, 0.970] | 0.963 / 0.955 | 17.1 (130) |
| YOLO26s + external pretrain | 0 | 0.982 [0.977, 0.992] | -0.002 [-0.006, +0.008] | 0.653 [0.638, 0.668] | +0.005 [-0.002, +0.014] | 0.960 [0.947, 0.971] | 0.951 / 0.969 | 51.3 (137) |
| YOLO26s + external pretrain | 1 | 0.982 [0.976, 0.987] | +0.005 [-0.002, +0.015] | 0.643 [0.627, 0.657] | +0.006 [-0.002, +0.014] | 0.963 [0.953, 0.972] | 0.965 / 0.961 | 51.4 (137) |

## Verdict per variant (rule above)

F1 and recall: each model at its own best-F1 point; seed spread of v1: F1 0.002, recall 0.009. Paired differences (seed 0 / seed 1) in brackets.

| variant | tests | AP50 | AP50:95 | F1 | recall |
|---|---|---|---|---|---|
| YOLOv8s-seg | older architecture, same recipe | no claim (-0.007 / -0.002) | no claim (-0.003 / -0.010) | no claim (-0.006 / -0.015) | no claim (-0.001 / -0.001) |
| YOLO11s-seg | previous architecture, same recipe | no claim (-0.006 / +0.001) | no claim (-0.030 / -0.002) | no claim (+0.001 / -0.001) | no claim (-0.014 / +0.012) |
| YOLO26n-seg | smaller model | no claim (-0.002 / +0.003) | no claim (-0.019 / +0.011) | no claim (-0.005 / -0.008) | no claim (-0.008 / -0.001) |
| YOLO26m-seg | larger model | no claim (-0.005 / +0.005) | no claim (-0.008 / +0.010) | no claim (-0.006 / +0.003) | no claim (-0.004 / +0.003) |
| YOLO26s crowd class | crowds as a 2nd class instead of greyed out | no claim (-0.004 / +0.002) | no claim (+0.006 / +0.006) | no claim (-0.011 / -0.004) | worse (-0.035 / -0.014) |
| YOLO26s crowds not marked | no greying, no class: crowd pixels are background | no claim (-0.003 / +0.003) | no claim (-0.003 / -0.028) | no claim (+0.000 / -0.008) | no claim (-0.005 / -0.011) |
| YOLO26s no augmentation | mosaic, flips, HSV, scale, translate off | no claim (-0.007 / +0.002) | worse (-0.021 / -0.020) | no claim (+0.003 / +0.000) | no claim (-0.009 / -0.004) |
| YOLO26s + external pretrain | 3 epochs on Sledevič v6 (SAM 2.1-b masks) before the same n40 fine-tune | no claim (-0.002 / +0.005) | no claim (+0.005 / +0.006) | no claim (+0.003 / +0.004) | no claim (+0.000 / +0.001) |

Level 1 leaves crowd regions out of the score (ignore regions), so the crowd variants can only show their effect outside crowds here; their effect on tracks next to crowds is a Level-3 question (tracker x detector grid).

## All models, all Level-1 metrics (val 2123, 12 frames, 740 bees)

Mean of the 2 seeds, (min–max of the seeds) where trained twice; 95 % intervals per run are in the per-run reports and in `all_models_val.png`. Board count error: bees on the board per frame, predicted vs. labelled. s / frame: measured on the Mac (v1: CPU, batch 1; SAM 3: MPS); the other YOLO models are within ~×1–3 of v1 by size. Human re-label: 2 frames, no AP (no scores).

| model | train frames | params (M) | AP50 | AP50:95 | precision | recall | F1 | mask IoU median | board count |err| median | train min (T4) | s / frame |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (no learning) | 0 | 0.0 | 0.642 | 0.236 | 0.805 | 0.731 | 0.766 | 0.71 | 7.0 | – | – |
| YOLO26s, 10 frames | 10 | 11.4 | 0.969 (0.967–0.971) | 0.648 (0.640–0.656) | 0.945 (0.942–0.948) | 0.951 (0.945–0.958) | 0.948 (0.947–0.950) | 0.85 (0.85–0.85) | 1.2 (1.0–1.5) | 16 | – |
| YOLO26s, 20 frames | 20 | 11.4 | 0.975 (0.972–0.978) | 0.641 (0.636–0.646) | 0.952 (0.946–0.958) | 0.961 (0.951–0.972) | 0.957 (0.955–0.959) | 0.84 (0.84–0.85) | 1.8 (1.5–2.0) | 19 | – |
| YOLO26s, 40 = detector v1 | 40 | 11.4 | 0.981 (0.977–0.984) | 0.642 (0.637–0.648) | 0.952 (0.946–0.958) | 0.964 (0.959–0.969) | 0.958 (0.957–0.959) | 0.84 (0.84–0.85) | 1.5 (1.0–2.0) | 36 | 0.076 |
| YOLOv8s-seg | 40 | 11.8 | 0.976 (0.976–0.977) | 0.636 (0.627–0.644) | 0.933 (0.930–0.935) | 0.963 (0.958–0.968) | 0.947 (0.944–0.951) | 0.84 (0.84–0.84) | 1.5 (1.0–2.0) | 13 | – |
| YOLO11s-seg | 40 | 10.1 | 0.978 (0.977–0.978) | 0.626 (0.618–0.635) | 0.952 (0.944–0.961) | 0.964 (0.955–0.972) | 0.958 (0.957–0.958) | 0.83 (0.83–0.84) | 2.0 | 21 | – |
| YOLO26n-seg | 40 | 3.1 | 0.981 (0.980–0.982) | 0.638 (0.629–0.648) | 0.944 (0.943–0.944) | 0.959 (0.958–0.961) | 0.951 (0.950–0.952) | 0.84 (0.84–0.84) | 1.8 (1.5–2.0) | 21 | – |
| YOLO26m-seg | 40 | 27.0 | 0.981 (0.979–0.982) | 0.643 (0.640–0.647) | 0.950 (0.938–0.962) | 0.964 (0.962–0.965) | 0.957 (0.951–0.962) | 0.84 (0.84–0.85) | 2.0 (1.5–2.5) | 44 | – |
| YOLO26s crowd class | 40 | 11.4 | 0.980 (0.980–0.980) | 0.648 (0.643–0.654) | 0.961 (0.958–0.963) | 0.940 (0.934–0.946) | 0.950 (0.946–0.954) | 0.85 (0.84–0.85) | 1.5 | 29 | – |
| YOLO26s crowds not marked | 40 | 11.4 | 0.980 (0.980–0.980) | 0.627 (0.609–0.645) | 0.952 (0.952–0.953) | 0.956 (0.949–0.964) | 0.954 (0.951–0.958) | 0.84 (0.83–0.84) | 1.5 (1.0–2.0) | 25 | – |
| YOLO26s no augmentation | 40 | 11.4 | 0.978 (0.977–0.979) | 0.622 (0.617–0.627) | 0.963 (0.962–0.963) | 0.957 (0.955–0.959) | 0.960 (0.959–0.961) | 0.84 (0.83–0.84) | 1.2 (1.0–1.5) | 17 | – |
| YOLO26s + v6 pretrain | 40 | 11.4 | 0.982 (0.982–0.982) | 0.648 (0.643–0.653) | 0.958 (0.951–0.965) | 0.965 (0.961–0.969) | 0.961 (0.960–0.963) | 0.84 (0.84–0.84) | 1.8 (1.0–2.5) | 51 | – |
| YOLO26s v6 only (none of our labels) | 0 | 11.4 | 0.911 | 0.564 | 0.919 | 0.841 | 0.878 | 0.83 | 5.5 | 30 | – |
| YOLOE-26s zero-shot | 0 | 15.3 | 0.225 | 0.139 | 0.482 | 0.347 | 0.404 | 0.83 | 22.0 | – | – |
| SAM 3 zero-shot, 644 px | 0 | 848.0 | 0.937 | 0.620 | 0.941 | 0.923 | 0.932 | 0.86 | 1.5 | – | 0.7 |
| SAM 3 zero-shot, 1008 px | 0 | 848.0 | 0.958 | 0.688 | 0.946 | 0.930 | 0.938 | 0.88 | 1.5 | – | 1.6 |
| human re-label (2 val frames only) | – | – | – | – | 0.968 | 0.968 | 0.968 | 0.91 | 0.5 | – | – |
