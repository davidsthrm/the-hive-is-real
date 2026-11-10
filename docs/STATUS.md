# STATUS – as of 11.11.2026

## Phase overview
| Phase | Content | Status |
|---|---|---|
| 0 | Setup (env, HF gate, Kaggle smoke test, repo) | ✅ |
| 1 | Scoping + lingering research (D1–D6) | ✅ 05.11. |
| 2 | Data exploration, ROI v1, annotation policy v1, tool, split v1 | ✅ PR merged into `main` |
| 3 | Labelling + detector v1 | 🔄 round 1 labelled (62/62), converted and checked; scorer, baseline, re-exported images and training notebook done; M1 trained (4 runs) and scored on val: AP50 0.97, F1 0.95 vs. baseline 0.65 / 0.77; next: pre-label round 2, learning curve |
| 4 | Tracking, renderer v1, track GT, one-time test evaluation | ⏳ |
| 5 | Dwell times + survival analysis, τ | ⏳ |
| 6 | Pass-through vs. lingering + share, renderer v2 | ⏳ |
| 7–9 | Discussion · German slides · rehearsal → 01.12.2026 | ⏳ |

## Recently completed
- **Lecture rules (10.11., decision 39)**: all rules and tips from the lecture slides (I–IV, 271 slides incl. handwritten ones) in `docs/lecture_rules.md`, imported by `CLAUDE.md`.
- **Round 1 labelled (10.11.)**: 62 frames by hand in X-AnyLabeling + SAM 2.1, ~5 min/frame. Audit against `splits/split_v1.json`: every PNG has its JSON, no empty labels, sizes match, only `bee` and `bee_crowd`, all polygons. Note: `checked` = false and `review_status` = "pending" everywhere (tool defaults, not a review mark).

  | split | frames | bee | bee_crowd |
  |---|---|---|---|
  | train | 10 | 685 | 47 |
  | val | 12 | 753 | 71 |
  | test | 40 (20 × 2123, 20 × 2125) | 1946 (2123: 1338, 2125: 608) | 155 (2123: 107, 2125: 48) |
  | **total** | 62 | 3384 | 273 |

  Round 2 (30 train frames) exported, not labelled yet.
- **Repo tidy-up (10.11., decisions 33–38)**: `roi.json` → `config/roi.json`; Phase 0 outputs → `reports/phase0/` (contact sheets in `contact_sheets/`); one ignore rule for all images/videos under `reports/`, mosaics no longer tracked; README rewritten as project summary, setup steps → `docs/setup.md`; new `CLAUDE.md`; clutter removed (`reports/.gitkeep`, `.DS_Store`, `__pycache__`). Kaggle: train + val there, test scoring once on the Mac (decision 34). Lingering research from Notion → `docs/research_lingering.md`.
- Split v1 (92 frames), ROI v1, annotation policy v1, crowding proxy (r = 0.71 vs. hand labels on 5 frames), tracking clips chosen.
- External-data experiment designed (conditional).

## Next steps (Phase 3, Notion page "Türsteher 3", branch `phase3/labelling`)
**Done 10.11.: step 1** – `scripts/20_convert_labels.py` + `src/tuersteher/labels.py`, policy v1.1 (decisions 40–41). Output `data/converted/v1.1_round1/` (COCO for train/val/test, YOLO for train/val = Kaggle upload, 18 MB); report `reports/phase3/convert_report_v1.1_round1.md`: 3,384 bees, 632 overlapping pairs (77 % < 5 %), 18 pairs > 20 % listed for review, opening changes median 0.8 % of a mask, self-checks passed (YOLO polygons = masks, COCO scored against itself = 1.0).
**Done 10.11.: step 2** – label check (`scripts/21_check_labels.py`), David reviewed the 18 overlap pairs (7 remain, accepted as touching bees; decision 45). Converted again: `data/converted/v1.1_round1_reviewed/` (crowds greyed) and `…_reviewed_crowdclass/` (crowd = class 1). Open: one val bee lost its `unsure` flag (`rec2123_seq028_f1500`, shape 60, x 648 y 303) – re-flag if still unsure, then re-convert.
**Evaluation plan decided** ([evaluation_plan.md](evaluation_plan.md), decisions 46–48): headline = lingering identification + share error (Level 3); Level 1 = mask AP50; val GT clip 064–065; τ frozen from non-test 2123 sequences.
**Done 10.11.: step 3** – Level-1 scorer `scripts/22_eval_masks.py` + `src/tuersteher/scoring.py` (decision 49): mask AP50 / AP50:95 with ignore regions, precision/recall/F1 at the operating point, board-count error, 95 % bootstrap intervals per light phase (frames, and whole sequences as sensitivity check), `--compare` for paired differences, test split locked behind `--final-test` with an access log. Checked three ways: built-in `--self-test` (8 cases with known answers, all pass), an audit of pycocotools' matching rules, and an independent re-implementation without pycocotools' evaluator that gives the same numbers in every subgroup and the same intervals. Not yet run on real self-check labels: David's blind re-label is still open.
**Done 10.11.: step 4** – non-learning baseline `scripts/23_baseline.py` (decision 51, S.30), two variants, all values set on the 10 train frames of 2123. Scores on **val** (12 frames, 740 bees; reports in `reports/phase3/eval/`):

  | baseline | AP50 [95 % interval] | AP50:95 | F1 at best threshold | board count error, median (of 62 bees) |
  |---|---|---|---|---|
  | naive (grey difference, one blob = one bee) | 0.010 [0.006, 0.015] | 0.002 | 0.056 [0.047, 0.067] | −50.5 |
  | tuned (brighter + more yellow than background, blobs split) | 0.645 [0.584, 0.704] | 0.237 | 0.767 [0.730, 0.800] (precision 0.81, recall 0.73) | −6.5 |

  Tuned by light phase: sunny F1 0.739, even F1 0.792. Weaknesses measured on train: bees that sit still all sequence are part of the background (0 of 5 found, the lingering bees we care about), small bees (recall 0.43 below 420 px), touching bees merged or over-split; masks are coarse (median IoU 0.71). Both variants go on the slide; 2125 values by scaling (decision 52). Full design, ~30 variants, failure analysis and what the number means: [reports/phase3/baseline_design.md](../reports/phase3/baseline_design.md).
**Done 10.11.: images re-exported** (decision 53): the labelling PNGs of 05.11. had a small systematic colour shift against every decode of the videos today (all 92 images, mean 1.2–1.6 grey levels; today's decode = Phase-0 frames bit for bit). All 92 images re-exported with the pinned decoder into `data/images_v2/` ([reexport_check.md](../reports/phase3/reexport_check.md)); converted again as `data/converted/v1.1_round1_reviewed_img2/` and `…_img2_crowdclass/` (labels byte-identical, only pixels new). Scorer and baseline now default to these; baseline scores unchanged (it reads the video, and the labels are the same).
**Done 10.11.: training prep** (decision 54, [research_training.md](research_training.md)): `ultralytics==8.4.208` and `opencv-python==5.0.0.93` pinned and installed; notebook `notebooks/train_yolo26seg.ipynb` (4 runs: grey / crowd class × seeds 0, 1 on the 10 train frames = M1); `scripts/24_predict.py` (model → prediction file on the re-exported images, CPU); `22_eval_masks.py --log` → `reports/phase3/runs.csv`. 2-epoch CPU debug run of the exact notebook code (S.76): notebook → weights → `24_predict.py` → scorer → `runs.csv` all work; boxes and masks align with the labels (row `y26s_grey_n10_s0_debug_val` in `runs.csv`, AP50 ≈ 0 as expected after 2 epochs).
**First Kaggle session 10.11. crashed (decision 55):** out of GPU memory in epoch 15 of the first run (batch already halved to 2 by Ultralytics in epoch 1). Cause: `mask_ratio` 2 makes the mask loss 4 × larger and it grows with the bees per mosaic image. Fix in the notebook: mask_ratio 4, less memory fragmentation, crashed runs are caught and reported, the batch that actually ran is recorded. Checked by a CPU debug run (Mac Python fixed, `lzma` works). Up to the crash the run learned fast (Ultralytics' own val mask mAP50 0.94 at epoch 11; no ignore regions and lower resolution, so not comparable with the baseline's 0.645 until scored with `22_eval_masks.py`).

**Done 11.11.: step 5 – M1 trained and scored** (Kaggle T4, 15–17 min per run, no crash, batch 4 held, peak 10.7–11.4 GB; weights in `data/models/tuersteher_runs/`). Val, 12 frames, 740 bees (reports in `reports/phase3/eval/`, rows in `runs.csv`):

  | run | AP50 [95 % interval] | AP50:95 | F1 [95 % interval] | precision / recall | board count error, median: signed / absolute |
  |---|---|---|---|---|---|
  | baseline tuned | 0.645 [0.584, 0.704] | 0.237 | 0.767 [0.730, 0.800] | 0.81 / 0.73 | -6.5 / 7.0 |
  | grey, seed 0 | **0.972 [0.965, 0.983]** | 0.657 | **0.950 [0.936, 0.964]** | 0.94 / 0.96 | +1.0 / 1.5 |
  | grey, seed 1 | 0.966 [0.952, 0.980] | 0.643 | 0.943 [0.924, 0.959] | 0.96 / 0.93 | -1.0 / 1.0 |
  | crowd class, seed 0 | 0.952 [0.932, 0.966] | 0.634 | 0.927 [0.913, 0.940] | 0.94 / 0.91 | -1.0 / 3.0 |
  | crowd class, seed 1 | 0.962 [0.944, 0.976] | 0.628 | 0.934 [0.917, 0.949] | 0.96 / 0.91 | -3.5 / 3.5 |

  Grey s0 minus baseline: AP50 +0.327 [+0.272, +0.391]. Seed spread (grey) 0.005 AP50. Grey vs. crowd class: see open questions (recommendation grey). Caveats: `best.pt` (Ultralytics) and the operating point were both picked on these val frames, so the numbers are slightly optimistic; the independent number is the one-time test at the end of Phase 4. The human ceiling (self-check re-label) is still open, so it is not known yet how close 0.97 is to the label noise. Errors (overlays): mostly at the front board edge and next to crowds; 13 of the 31 missed bees are covered by a detection with IoU 0.25–0.5, i.e. found but with a mask too poor to count.
**Done 11.11.: figures** (`scripts/25_figures.py`, reads saved scores only): `reports/phase3/figures/` – `scores_val.png` (AP50 / F1 with intervals, all models), `pr_val.png`, `training_curves.png` (Ultralytics' metric per epoch, best.pt marked), `confidence_val.png` (right / false per confidence bin, basis for pre-label thresholds), `overlays_y26s_grey_n10_s0/` (each val frame with right / false alarm / missed / ignore regions + contact sheet; dataset pixels, local only). `scoring.match` now also returns which detection matched which bee (for the overlays; self-test passes).

**David:**
1. Decide grey vs. crowd class and the pre-label scheme (both in [open-questions.md](open-questions.md), with recommendation).
2. ~~Kaggle session M1~~ done 11.11. Next session (learning curve) after round 2: steps in [setup.md § 4](setup.md) (pack zip → private dataset → import notebook → GPU T4 + internet → check cells 1–3 → Save & Run All → download zip into `data/models/`).
3. Blind re-label of the 2 self-check frames (`data/labelling/selfcheck/`, decision 43), then `python scripts/22_eval_masks.py --pred data/labelling/selfcheck` = human ceiling.

**Plan (next):**
6. Pre-labelling of the 30 round-2 frames by `y26s_grey_n10_s0` (new output mode of `24_predict.py`: X-AnyLabeling JSON next to the round-2 PNGs, never overwriting; scheme pending David's choice, see open questions); David corrects in X-AnyLabeling and logs minutes per frame (slide: by hand ~5 min/frame vs. correcting).
7. Detector v1: learning curve 10/20/40 frames × 2 seeds, one Kaggle session (val AP50 with CI; grey only if David agrees), error analysis with the val overlays (front edge, crowds, poor masks, light phase); decide Phase 4 or round 3. Round 3 unlikely: time (presentation 01.12.) is better spent on tracking.
8. Phase 4 preparation: stay clicker tool + stay log for the val GT clip 2123 seq 064–065 (#47).

**Evaluation rules:** 2125 and test never drive decisions (2123 val only); test evaluated once at the end of Phase 4; generalisation = 2123-test vs. 2125-test gap (one setup); 2125 inference for stay durations in Phase 5 is allowed; all scores with bootstrap CIs over frames.

**Done when:** 92 frames labelled and checked, converter in repo, detector v1 + learning curve + error analysis logged; test set untouched.
