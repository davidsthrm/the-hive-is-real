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

## Status (25.11.2026)

- **Phase 3 done (16.11.):** detector v1 (YOLO26s-seg, 40 train frames) reaches validation mask AP50 0.984 (95 % interval 0.980–0.989) against 0.642 for the tuned baseline; F1 0.957 on all 12 val frames; on the 2 blindly re-labelled frames the detector reaches F1 0.962 vs. human agreement 0.968. Learning curve 10 / 20 / 40 frames: small gains for finding bees, none for outline sharpness.
- **Phase 4 (since 16.11.):** detector selection closed (21.11.): fifteen trained variants and SAM 3 zero-shot are tied with detector v1 or worse. The bottleneck is tracking: after 15 attempts the product pipeline P1 (ByteTrack + tight stitching) follows 44 % of the hand-clicked bees through at least 80 % of their stay (goal 75 %); the limit is bees hidden under other bees. Hand-clicked train tracks for a learned link model are being added (decision 84). Freeze and one-time test done 25.11. (below).
- **Phase 5–6 (built and independently reviewed 23.11., non-test 2123 video):** dwell times of the bees arriving on the board in 32.5 min of video split into two processes (passing, mean 3.2 s; lingering, mean ~100 s); the threshold between them is **τ ≈ 12 s** (95 % interval 10.1–14.2; frozen at 12 s on 25.11.). Share of arrivals staying longer than τ: **42 % (40–45 %)**, between 37 % and 49 % in each 5-minute window, no trend. On the hand-clicked val clip the pipeline gets this share within −0.06 (interval −0.25 to +0.15) and finds lingering stays with F1 0.72. Renderer v2 shows each bee's dwell time and colours lingering bees. The freeze-and-test runner refuses any test access before the freeze.
- **One-time test done (25.11., decision 98):** settings frozen (P1 tracker, τ = 12 s, stays > 0.25 s), test run once. Finding bees transfers to the unseen recording 2125: detector mask AP50 0.983 (2123 test) vs. 0.974 (2125), gap +0.009 (interval −0.006 to +0.023), while the non-learning baseline falls from 0.687 to 0.303. Lingering verdict per stay: F1 0.58 (2123 test clip) and 0.65 (2125 clip), 0.72 on val. Share of lingering arrivals, predicted minus hand-clicked: −0.24 (−0.38 to −0.09) on the 2123 test clip, +0.14 (−0.09 to +0.37) on the 2125 clip, so a single 60-s clip can be off by up to a quarter in either direction. One unseen setup only. All numbers: [docs/results/test_results.md](docs/results/test_results.md). On the whole videos with the frozen settings: 43 % (41–45 %) of 6,512 arrivals in 2123 stay longer than τ (37 % to 49 % per 5-minute window, no trend); 72 % (65–78 %) of 837 arrivals in 2125, but 80 % of the 2125 arrivals end out of sight (crowd, lost), so that number depends on how lost bees are counted (47 % if lost means left).
- **Presentation frame (24.11.):** slide design system "Die Türsteher" (decision 94) and the hand-off [docs/presentation_brief.md](docs/presentation_brief.md) with a number ledger; open results stay slots until measured.
- **Final presentation:** 01.12.2026 (DHBW, Prof. Schutera). Details: [docs/STATUS.md](docs/STATUS.md).

## Repository
```
AGENTS.md             instructions for every coding agent (CLAUDE.md only imports it)
config/               landing-board ROI, label classes and flags, label fix lists (versioned), design-system tokens
design/               design system for slides and every visual: rules, CSS, components and slide templates
splits/split_v1.json  frozen train/val/test split
docs/                 research, evaluation plan, lecture rules, decisions, status, policy (old versions in archive/), how-tos, slide drafts
scripts/              numbered pipeline scripts (0x setup, 1x Phase 2, 2x Phase 3, 3x Phase 4, 4x Phase 5, 5x Phase 6)
src/tuersteher/       shared helpers (dataset access, label conversion, scoring, tracking, survival analysis, style = design system for every visual)
notebooks/            Kaggle GPU notebooks
reports/models/       scores and charts per model (baseline, human ceiling, yolo26) + run log
reports/phaseN/       other generated results per phase (label and data reports; images stay local)
data/                 not in Git: videos, labelling images, labels, predicted masks
```

## Setup
Python environment, Hugging Face access and Kaggle: see [docs/reference/setup.md](docs/reference/setup.md).
