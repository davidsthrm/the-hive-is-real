# Die Türsteher – Verweildauer von Bienen auf dem Flugbrett

How long does a honeybee stay on the landing board of its hive? Most bees just pass through on their way in or out; some stay and linger at the entrance. This project measures the stay of every single bee automatically and estimates what share of bees lingers – a number a beekeeper can follow over the day.

## Goal and approach
- **Measure how long, not what:** the project measures stay durations; it does not classify behaviour.
- **Passing vs. lingering from the data:** stay durations are analysed with survival analysis (Kaplan–Meier, with censored stays); a threshold τ estimated from the data separates passing from lingering bees, instead of a separate classifier.
- **Output for the beekeeper:** number of stays, lingering stays and their share, per recording and per 5-minute window.
- **Seeing what the model does:** a renderer plays the clips with masks, track IDs, the board ROI and each bee's running dwell time, and highlights bees that linger (debug version `34_render.py`, demo version `51_render_v2.py`).
- **Pipeline:** bee instance segmentation → tracking → stay duration inside the board ROI → survival analysis → τ → share of lingering bees.

## Dataset
[mrkschtr/thehiveisreal](https://huggingface.co/datasets/mrkschtr/thehiveisreal): 96 clips of 30 s (59.94 fps, 1080×1920) from two hive-entrance recordings (2123, 2125). Cite as *Schutera, Mark, thehiveisreal (2026)*.
Licence CC-BY-NC-4.0, gated: no frames, labels or model weights are stored in this repository.

## Status (26.11.2026)
- **Done:** pipeline frozen and tested once (25.11., decision 98). Presentation 01.12.2026 (DHBW, Prof. Schutera); slides and rehearsal left. Current state: [docs/STATUS.md](docs/STATUS.md); German study guide for the talk and Q&A: [docs/lernsuite/](docs/lernsuite/README.md).
- **Finding bees:** detector v1 (YOLO26s-seg, 40 hand-labelled train frames) reaches mask AP50 0.983 on the 2123 test frames and 0.974 on the unseen recording 2125 (gap +0.009, interval −0.006 to +0.023); the non-learning baseline falls from 0.687 to 0.303. On val it is close to human agreement (F1 0.962 vs. 0.968 on 2 blindly re-labelled frames).
- **Following bees:** the product pipeline P1 (ByteTrack + tight stitching) follows 44 % of the hand-clicked val bees through at least 80 % of their stay; the limit is bees hidden under other bees. Fifteen tracking attempts, CoTracker3, a learned link model and a learned bee identity did not beat it.
- **Passing vs. lingering:** stay durations split into two processes (passing, mean 3.2 s; lingering, mean ~100 s); the threshold between them is **τ = 12 s** (95 % interval 10.1–14.2). The verdict "lingering" per stay reaches F1 0.72 on val, 0.58 and 0.65 on the two test clips.
- **The beekeeper's number:** on the whole 2123 video 43 % (41–45 %) of 6,512 arriving bees stay longer than τ, 37–49 % per 5-minute window, no trend; in 2125 72 % (65–78 %) of 837, but 81 % of those arrivals end out of sight, so the number depends on how lost bees are counted (47 % if lost means left). On a single 60-s test clip the share was off by −0.24 (2123) and +0.14 (2125). One unseen setup only. Every number: [docs/results/README.md](docs/results/README.md).

## Repository
```
README.md          this page
AGENTS.md          instructions for every coding agent (CLAUDE.md only imports it)
docs/              written by hand: what we did, why, and what it means (status, results, method, decisions, slides): docs/README.md
scripts/           numbered pipeline scripts: scripts/README.md says which does what
src/tuersteher/    shared code (scoring, tracking, stays, survival analysis, test gate, design-system style)
reports/           written by the scripts: raw scores, tables and figures by pipeline step, never edited by hand: reports/README.md
config/            landing-board ROI, GT clip registry, label classes and fixes (versioned), design tokens
splits/            the frozen train/val/test split
design/            design system for the slides and every visual
notebooks/         Kaggle GPU notebooks
data/              not in Git: videos, labels, weights, detections, tracks, hand clicks; side tracks in data/archive/ (map: data/README.md, local)
```

## Setup
Python environment, Hugging Face access and Kaggle: see [docs/reference/setup.md](docs/reference/setup.md).
