# Input for CLAUDE.md

## Goal
Train a bee instance-segmentation detector + tracker on the hive-entrance videos of "The Hive is Real", measure how long each bee stays on the landing board, and use survival analysis (Kaplan–Meier, censoring) to separate passing from lingering bees and report the share of lingering bees. University project (DHBW, Prof. Schutera), presentation 01.12.2026.

## Tech stack
- Python 3.12.3 (pyenv), `.venv`, `requirements.txt`: torch, torchvision, opencv-python, numpy, pandas, tabulate, matplotlib, huggingface_hub, datasets. (`environment.yml` for conda also exists from Phase 0; whether still used: **unclear**.)
- Own helpers: `src/tuersteher/data.py` (metadata, runs, selective download, frame reading).
- Labelling: X-AnyLabeling 4.3.1 + SAM 2.1 Small, own venv `~/Dev/DHBWcode/tools/xanylabeling-venv` (outside repo).
- Planned: Ultralytics YOLO26-seg (AGPL-3.0), built-in ByteTrack / BoT-SORT for tracking; survival analysis library **unclear** (not chosen).
- Hardware: training on Kaggle GPU (decided 06.11.); MacBook M4 Pro (MPS) for debug runs; NVIDIA Spark = add-on. Code must be device-agnostic (`--device cuda|mps|cpu`).
- Always run Python via `.venv/bin/python`.

## Data
- HF dataset `mrkschtr/thehiveisreal`, gated, CC-BY-NC-4.0, cite "Schutera, Mark, thehiveisreal (2026)". **Never redistribute or commit frames/labels. Only exception: a private Kaggle dataset for training (Prof approved). Never public, never Notion.**
- 96 clips × 30 s, 59.94 fps, 1080×1920 portrait, 9.29 GB, in `data/raw/videos/recXXXX_seqNNN.mp4`.
- Recording 2123: seq 015–089, camera stable; sunny/shadowed phase (seq ≤ 35) and even-light phase.
- Recording 2125: seq 000–020, different setup; seq 000 frames 0–600 excluded (camera set-up); from seq 014 board ~4 px lower, ~3 px right.
- Bees ~35–45 px long at full resolution → never downscale.
- Labelling images: `data/labelling/round1|2/*.png` (board strips, lossless) + X-AnyLabeling `.json` next to each (source of truth). Git-ignored.
- External (planned, conditional): `data/external/` (Sledevič 2023, CC BY 4.0), git-ignored.

## `config/roi.json` (v1, 05.11.2026; moved from the repo root on 10.11.2026)
- One landing-board polygon per recording in full-resolution pixel coordinates `[x, y]`, plus valid frames, notes and the reason for each border.
- On board = **centroid of the visible mask inside the polygon** (policy rule 2); applied at tracking/evaluation time, not while labelling.
- Read by every stage; any change = version bump, never silent edit.

## `splits/`
- `splits/split_v1.json`: time blocks (rec 2123: train seq 15–24, 36–61, 73–89; val 26–28, 63–65; test 30–34, 67–71; buffer 25, 29, 35, 62, 66, 72), all of 2125 = test; frame list with split, light phase, crowding, labelling round; tracking GT clips.
- 92 frames: 40 train / 12 val / 40 test. Round 1 = 62 hand-labelled; round 2 = 30 train frames, model-pre-labelled + corrected.
- Table copy: `reports/phase2/split/frames_v1.csv`. New split = new file (`split_v2.json`), never edit.

## Evaluation protocol (binding)
- **2125 never drives a decision:** model selection, early stopping and all settings come only from the 2123 validation set.
- **The test set is evaluated once,** at the end of Phase 4.
- **Generalisation result = gap between the 2123 test and the 2125 test.** It covers one unseen setup only, so don't claim more.
- **Allowed:** running the finished model on 2125 in Phase 5 to measure stay durations. That is using the model, not training or tuning it.
- **Scores always carry confidence intervals** from a bootstrap over frames.

## Commands
```bash
# setup
source .venv/bin/activate        # created with: python -m venv .venv; pip install -r requirements.txt
hf auth login                    # read token; never in code, Git, Notion or chat
python scripts/00_check_env.py
python scripts/01_inspect_dataset.py
python scripts/02_download_sequences.py [--sample]
python scripts/03_extract_frames.py
# phase 2 (done)
python scripts/11_roi_proposals.py   # → reports/phase2/roi/roi_candidates.json
python scripts/12_policy_examples.py
python scripts/13_crowding.py [--recs 2123 2125]
python scripts/14_lingering_windows.py
python scripts/15_make_split.py      # → splits/split_v1.json
python scripts/16_export_labelling_images.py  # never overwrites existing files
# labelling tool
cd ~/Dev/DHBWcode/tools && source xanylabeling-venv/bin/activate && xanylabeling
```
- Training / evaluation: **not yet existing** (planned: `scripts/20_convert_labels.py`, `scripts/21_prelabel.py`; training script name **unclear**).

## Conventions
- Scripts numbered by phase (`0x` setup, `1x` Phase 2, `2x` Phase 3); docstring with run command, outputs and reasoning.
- Outputs to `reports/phaseN/…`; every run logged in `reports/phase3/runs.csv` (config, split version, seed, metrics).
- Git: one branch per phase (`phaseN/<name>`; Phase 3 = `phase3/labelling`), PR into `main` at phase end; David runs git commands, Claude supplies them (agreed Phase 2; may be revisited in Claude Code). Commits end with Co-Authored-By line.
- Docs: frozen versioned copies in repo (`docs/annotation_policy_v1.md`); research summary `docs/research_lingering.md` (from the Notion page, 10.11.2026); lecture rules `docs/lecture_rules.md` (all rules from the lecture slides, binding, imported by CLAUDE.md); living versions in Notion (hub "Die Türsteher", pages Requirements & Grading, Research: Lingering, Data & Annotation Policy, Model & Evaluation, Presentation; task pages "Türsteher N").
- Language: code/docs English; slides German (glossary in Notion).

## Do
- Keep Prof. Schutera's requirements (Intro/Method/Results/Discussion/Smart & Aesthetic) in view; tie every step to a slide.
- Work precisely; ask David when unsure (options + recommendation, not guesses).
- Always explain what was done, plus background: how it works and why this way instead of the alternative.
- Research: primary sources, essentials only; ask David for paywalled PDFs instead of using weaker sources.
- Val/test labels by hand only; test set locked until the one-time evaluation at the end of Phase 4.
- Select models, stop training and tune settings on the 2123 validation set only.
- Report every score with a bootstrap-over-frames confidence interval.
- Report distributions and CIs, per subgroup (2123 sunny / 2123 even / 2125).

## Don't
- No behaviour analysis/classification or anything outside the registered topic.
- No data, frames, labels, weights or tokens in Git or Notion; Kaggle only as a private dataset/notebook.
- No model pre-labels in val/test; no external data in val/test.
- Don't overwrite labels or versioned files (`config/roi.json`, `splits/split_v1.json`, policy v1); bump the version.
- Don't downscale frames for training.
- Never use 2125 (or the test set) for model selection, early stopping or settings; never evaluate on test before the end of Phase 4.
- Don't claim general robustness from the 2123-vs-2125 gap: one unseen setup only.
