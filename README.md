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

## Results (project complete, 01.12.2026)
- **Done:** solo project for the course *Intelligence Engineering* (DHBW Ravensburg, Prof. Schutera), presented on 01.12.2026. Detector and tracker frozen and tested once (25.11., decision 98); stay typing with the fragment rule, slit band and front-edge band, τ refitted, test clips rescored after the first test and labelled so (30.11., decisions 114–115). Final state and what would come next: [docs/STATUS.md](docs/STATUS.md); German explanation of the method and every number: [docs/lernsuite/](docs/lernsuite/README.md).
- **Finding bees:** detector v1 (YOLO26s-seg, 40 hand-labelled train frames) reaches mask AP50 0.983 on the 2123 test frames and 0.974 on the unseen recording 2125 (gap +0.009, interval −0.006 to +0.023); the non-learning baseline falls from 0.687 to 0.303. On val it is close to human agreement (F1 0.962 vs. 0.968 on 2 blindly re-labelled frames).
- **Following bees:** the product pipeline P1 (ByteTrack + tight stitching) follows 40 % of the hand-clicked val bees (33 % and 37 % on the test clips) with one track through at least 80 % of their stay; the limit is bees hidden under other bees. Fifteen tracking attempts, CoTracker3, a learned link model and a learned bee identity did not beat it.
- **Start and end of a stay:** an end counts as observed only with evidence: the bee vanished in the slit band (1.5 bee lengths, calibrated on hand-followed entries), left over the front edge (1 bee length) or crossed the board line. A track break with a new piece within 1 s and 1 bee length is censored and starts no new arrival. Distances are in bee lengths, so 2125 is scaled ×1.5.
- **Passing vs. lingering:** stay durations split into two processes (passing, mean 1.6 s, a quarter; lingering, mean 72 s, three quarters); the threshold between them is **τ = 4.5 s** (fit 4.37 s, 95 % interval 2.7–6.9; sensitivity across modelling choices 0.8–20 s). The verdict "lingering" per stay reaches F1 0.69 on val, 0.66 and 0.76 on the two test clips (chance 0.48 / 0.45 / 0.40).
- **A mistake found by the test, and how it was handled:** in the first test (25.11.) the share was off in opposite directions on the two test clips (−24 points in 2123, +14 in 2125). Opposite signs point to a systematic error rather than noise. An audit on val and train data, without opening the test files, traced it to one uncalibrated rule: the slit strip that typed an end as "entered the hive" was 0.63 bee lengths deep, while hand-followed bees vanish at a median of 1.07. So track breaks just below the slit were counted as entries. The rule was recalibrated on hand clicks from val and train (1.5 bee lengths, plus the fragment rule; decisions 114–115), τ was refitted on non-test data, and the test clips were scored again. The numbers below are therefore **not a blind test**. The first test stays on record unchanged ([test_results.md](docs/results/test_results.md) §1–4), and both runs are in `reports/test/test_access.log`.
- **The beekeeper's number:** on the whole 2123 video **77 % (75–79 %) of 3,591 arriving bees stay longer than τ**, 74–83 % per 5-minute window, no trend; in 2125 81 % (75–86 %) of 538. 73 % (2123) and 83 % (2125) of the arrivals are censored, mostly track breaks after which the bee goes on. On the hand-clicked clips the share is off by −0.09 (val), −0.14 (test 2123) and +0.03 (test 2125). One unseen setup only. Every number: [docs/results/README.md](docs/results/README.md).

## Repository
```
README.md          this page
docs/              written by hand: what we did, why, and what it means (status, results, method, decisions, research): docs/README.md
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
Python environment, Hugging Face access and Kaggle: see [docs/reference/setup.md](docs/reference/setup.md). To rerun the pipeline you need your own access to the gated dataset; the scripts are numbered in pipeline order ([scripts/README.md](scripts/README.md)).

## Licence and data
- **Code and docs:** © 2026 the author (GitHub: davidsthrm), all rights reserved. The repository is public so the work can be read; no licence to reuse it is granted. Ask if you want to use something.
- **Dataset:** *Schutera, Mark, thehiveisreal (2026)*, CC-BY-NC-4.0, gated on Hugging Face. Not included here: no frames, crops, videos, labels, tracks or model weights are in this repository or its history.
- **Third-party:** Ultralytics YOLO is AGPL-3.0; the trained weights are not published.
