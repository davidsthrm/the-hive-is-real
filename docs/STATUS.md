# STATUS – as of 15.11.2026

## Phase overview
| Phase | Content | Status |
|---|---|---|
| 0 | Setup (env, HF gate, Kaggle smoke test, repo) | ✅ |
| 1 | Scoping + lingering research (D1–D6) | ✅ 05.11. |
| 2 | Data exploration, ROI v1, annotation policy v1, tool, split v1 | ✅ PR merged into `main` |
| 3 | Labelling + detector v1 | 🔄 round 1 labelled (62/62), converted and checked; scorer, baseline, re-exported images and training notebook done; M1 trained and scored (val AP50 0.97 vs. baseline 0.65), human ceiling F1 0.968, round 2 corrected (30/30); next: wasp check, then learning curve |
| 4 | Tracking, renderer v1, track GT, one-time test evaluation | ⏳ |
| 5 | Dwell times + survival analysis, τ | ⏳ |
| 6 | Pass-through vs. lingering + share, renderer v2 | ⏳ |
| 7–9 | Discussion · 3 German slides or one page (S.15, decision 2) · Q&A prep · rehearsal (15 min) → 01.12.2026 | ⏳ |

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

**Done 11.11.: human ceiling (step A)** – David's blind re-label of 2 val frames (`rec2123_seq027_f0300` sunny, `rec2123_seq065_f1500` even) scored against his round-1 labels ([report](../reports/phase3/eval/human_ceiling_selfcheck_val.md)): **F1 0.968** (122 right / 4 / 4, 126 scored bees), mask IoU median 0.91 (p10 0.79), board count off by ≤ 1. Same two frames, same rules: grey s0 F1 0.925 (IoU 0.86), grey s1 0.921, baseline 0.714 (IoU 0.71). So M1 is still below human agreement in finding bees and clearly in mask sharpness: more train data can still pay off. Caveats: n = 2 frames (one per light phase), so no usable interval; the model rows count 5 more bees (131) because the human row ignores bees inside the second labelling's crowd regions (decision 50). Not drawn into `scores_val.png`: different frame set.

**Done 11.11.: pre-labels round 2 (step B)** – `24_predict.py --prelabel 2` (decisions 56, 57): 30 X-AnyLabeling files in `data/labelling/round2/` from `y26s_grey_n10_s0` ([report](../reports/phase3/prelabel_round2.md)): 1,563 `bee`, 1,086 `bee_check` (36 per frame; about 20 of them inside crowds, see decision 57), polygon round trip IoU median 0.99 (min 0.84). Dry run in a scratch folder first; a leftover `bee_check` stops the label reader. How to correct: [labelling_howto.md](labelling_howto.md#correct-the-round-2-pre-labels-decisions-56-57).

**Done 15.11.: round 2 corrected (step C)** – 30 frames: 2,468 bees (2,155 kept from the model, 313 drawn by hand), 135 crowd regions, no `bee_check` left (decision 57's cleanup unused). Correction time not logged (decision 59).
**Found 12.–15.11.: wasps labelled as bees** in round 1 (also val/test). Policy v1.1 has no rule for other insects. First look (colour ranking of all 5,852 labelled bees, crops checked by Claude): only a handful of wasp-like candidates (e.g. one in val `rec2123_seq027_f1500`, maybe one in test `rec2123_seq031_f0900`); sunlit honeybees look yellow-banded too at ~40 px, so colour alone cannot decide. Review sheet (local): `reports/phase3/wasp_check/candidates.png` + `candidates.csv`.

**David:**
1. **Now: wasp review** – look at `reports/phase3/wasp_check/candidates.png`, mark each id y / n / ? in the last column of `candidates.csv`, add rows for wasps you remember that are not on the sheet (file + rough x, y). Then decide: wasps not labelled (recommended) or a wasp class (open questions).
2. Later: review the overlap pairs that `21_check_labels.py` flags in round 2 (step D), then Kaggle session 2 (step E).

**Plan (next, 15.11.; Phase 4 starts only after the PR):**
- W. *Claude, after David's review and decision:* policy **v1.2** (rule 15: other insects), label version v1.2 = copy of round 1, round 2 and self-check labels with the confirmed wasps removed (doubtful → `bee` + `unsure`) in a new folder (originals untouched); converter and scorer read the label root as an option; baseline, M1 and human ceiling re-scored on the v1.2 val labels so every number rests on the same labels.
- D. *Claude:* label check of round 2 (`21_check_labels.py`: overlaps > 20 %, duplicates, tiny bees) → *David* reviews flagged pairs → conversion of round 1 + 2 (v1.2, grey, `data/images_v2`) → learning-curve subsets n10 (M1's frames) / n20 (+10 round-2 frames, stratified by light phase, fixed seed) / n40 → notebook (grey only, 3 sizes × seeds 0, 1 = 6 runs, all on v1.2 labels so the curve is comparable) → zip.
- E. *David:* Kaggle session 2 (~1.5 h GPU).
- F. *Claude:* score on val, learning-curve chart, error analysis with overlays, vs. human ceiling; detector v1 = best n40 seed picked on val. *David:* decide round 3 / split v2.
- G. *Claude:* close Phase 3 in all docs. *David:* PR `phase3/labelling` → `main` (commands from Claude), then branch `phase4/tracking`.
Then (proposal, dates rough): Phase 4 tracking + renderer v1 + stay log of the val GT clip + one-time test evaluation (~17.–22.11.); Phase 5 dwell times, survival analysis, τ (~23.–25.11.); Phase 6 share of lingering bees + renderer v2 (~26.11.); Phases 7–9 three slides, Q&A prep, rehearsal (~27.11.–01.12.).

**Evaluation rules:** 2125 and test never drive decisions (2123 val only); test evaluated once at the end of Phase 4; generalisation = 2123-test vs. 2125-test gap (one setup); 2125 inference for stay durations in Phase 5 is allowed; all scores with bootstrap CIs over frames.

**Done when:** 92 frames labelled and checked, converter in repo, detector v1 + learning curve + error analysis logged; test set untouched.
