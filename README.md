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

## Status (10.11.2026)
- Done: data exploration, landing-board ROI v1, annotation policy (v1.1), split v1 (92 frames: 40 train / 12 val / 40 test, split by time block; recording 2125 is test only, to measure the gap to an unseen setup).
- Now (Phase 3): labelling round 1 finished (62 frames, 3,384 bees, 273 crowd regions), checked and converted to training/scoring formats; scorer for mask quality and a non-learning baseline are in place (validation mask AP50 0.645, 95 % interval 0.584–0.704); first detector M1 (YOLO26s-seg, trained on 10 frames) reaches validation mask AP50 0.972 (0.965–0.983) and F1 0.950 (human agreement F1 0.968); round 2 (30 frames) pre-labelled by M1 and corrected by hand; next: wasp check, learning curve, then tracking (Phase 4).
- Final presentation: 01.12.2026 (DHBW, Prof. Schutera).

## Repository
```
config/roi.json       landing-board ROI per recording (versioned)
splits/split_v1.json  frozen train/val/test split
docs/                 research, evaluation plan, lecture rules, decisions, status, policy, how-tos
scripts/              numbered pipeline scripts (0x setup, 1x Phase 2, 2x Phase 3)
src/tuersteher/       shared helpers (dataset access, label conversion, scoring)
notebooks/            Kaggle GPU notebooks
reports/phaseN/       generated results per phase (images stay local)
data/                 not in Git: videos, labelling images, labels, predicted masks
```

## Setup
Python environment, Hugging Face access and Kaggle: see [docs/setup.md](docs/setup.md).
