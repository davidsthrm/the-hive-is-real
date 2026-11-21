# Die Türsteher – Verweildauer von Bienen auf dem Flugbrett

How long does a honeybee stay on the landing board of its hive? Most bees just pass through on their way in or out; some stay and linger at the entrance. This project measures the stay of every single bee automatically and estimates what share of bees lingers – a number a beekeeper can follow over the day.

## Goal and approach
- **Measure how long, not what:** the project measures stay durations; it does not classify behaviour.
- **Passing vs. lingering from the data:** stay durations are analysed with survival analysis (Kaplan–Meier, with censored stays); a threshold τ estimated from the data separates passing from lingering bees, instead of a separate classifier.
- **Output for the beekeeper:** number of stays, lingering stays and their share, per recording and per 5-minute window.
- **Seeing what the model does:** a renderer plays the clips with masks, track IDs, the board ROI and each bee's running dwell time, and highlights bees that linger (debug version in Phase 4, demo version in Phase 6).
- **Pipeline:** bee instance segmentation → tracking → stay duration inside the board ROI → survival analysis → τ → share of lingering bees.

## Dataset
[mrkschtr/thehiveisreal](https://huggingface.co/datasets/mrkschtr/thehiveisreal): 96 clips of 30 s (59.94 fps, 1080×1920) from two hive-entrance recordings (2123, 2125). Cite as *Schutera, Mark, thehiveisreal (2026)*.
Licence CC-BY-NC-4.0, gated: no frames, labels or model weights are stored in this repository.

## Status (21.11.2026)

- **Phase 3 done (16.11.):** detector v1 (YOLO26s-seg, 40 train frames) reaches validation mask AP50 0.984 (95 % interval 0.980–0.989) against 0.642 for the tuned baseline; F1 0.957 vs. human agreement 0.968. Learning curve 10 / 20 / 40 frames: small gains for finding bees, none for outline sharpness.
- **Phase 4 (since 16.11.):** stay ground truth clicked by hand (val clip V1 done, 167 bees in 30 s; two 60-s test clips for the one-time test). **Detector selection closed (21.11.):** detector v1 stays. Fifteen trained variants (YOLOv8s, YOLO11s, YOLO26n/m, crowd handling, augmentation, pretraining on 6,644 public bee frames, box-only models) are tied with it or worse, and v1 is within ~0.01 F1 of a human labelling the same frames twice; SAM 3 without training comes close (F1 0.94) but cannot gain measurably and is ~15–20× slower. The remaining error is tracking: on V1 the trackers still cut one stay into 6–20 pieces, so the predicted share of lingering bees is far too low (0.04–0.12 vs. 0.60). Next: tracker tuning on V1, τ fit and freeze (22.11.), one-time test, then dwell times and survival analysis (Phase 5).
- **Final presentation:** 01.12.2026 (DHBW, Prof. Schutera). Details: [docs/STATUS.md](docs/STATUS.md).

## Repository
```
AGENTS.md             instructions for every coding agent (CLAUDE.md only imports it)
config/               landing-board ROI, label classes and flags, label fix lists (versioned)
splits/split_v1.json  frozen train/val/test split
docs/                 research, evaluation plan, lecture rules, decisions, status, policy (old versions in archive/), how-tos
scripts/              numbered pipeline scripts (0x setup, 1x Phase 2, 2x Phase 3, 3x Phase 4)
src/tuersteher/       shared helpers (dataset access, label conversion, scoring)
notebooks/            Kaggle GPU notebooks
reports/models/       scores and charts per model (baseline, human ceiling, yolo26) + run log
reports/phaseN/       other generated results per phase (label and data reports; images stay local)
data/                 not in Git: videos, labelling images, labels, predicted masks
```

## Setup
Python environment, Hugging Face access and Kaggle: see [docs/reference/setup.md](docs/reference/setup.md).
