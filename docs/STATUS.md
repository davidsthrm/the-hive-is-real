# STATUS – as of 10.11.2026

## Phase overview
| Phase | Content | Status |
|---|---|---|
| 0 | Setup (env, HF gate, Kaggle smoke test, repo) | ✅ |
| 1 | Scoping + lingering research (D1–D6) | ✅ 05.11. |
| 2 | Data exploration, ROI v1, annotation policy v1, tool, split v1 | ✅ PR merged into `main` |
| 3 | Labelling + detector v1 | 🔄 round 1 labelled (62/62), converter done, label check next |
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
**Step 2 in progress (10.11.)**: `scripts/21_check_labels.py` → `reports/phase3/label_check.md` + review sheets (local): 18 overlap pairs > 20 % (0 near-duplicates), 0 bees shorter than ⅓ bee. **David:** review the 18 pairs with [labelling_howto.md](labelling_howto.md), note verdicts in the report, then re-run 21 and the converter with a new `--name`.
**In a few days:** blind re-label of the 2 self-check frames in `data/labelling/selfcheck/` (decision 43), ideally before reviewing pair #4 (same frame).
**Evaluation plan drafted:** [evaluation_plan.md](evaluation_plan.md) (3 levels; headline = lingering identification + share error; open decisions in open-questions).
1. `scripts/20_convert_labels.py`: X-AnyLabeling JSON (source of truth) → COCO (with flags, `iscrowd` for `bee_crowd`) + YOLO-seg; overlaps resolved per rule 6; light morphological opening per mask (decision 31, kernel tested on the 5 tool-test frames, changed pixels reported → policy v1.1).
2. Label check report (missing labels, unknown classes, masks < ⅓ bee, overlaps > 20 %, masks in plate hole, bees per frame per split) → David reviews flagged cases (~15 min).
3. Training on Kaggle (decided 06.11., Prof approved): train + val as one private Kaggle dataset (YOLO-seg, no test entry; test stays on the Mac, decision 34), private notebook, pinned Ultralytics version; Mac only for quick debug runs; Spark = add-on.
4. Baseline without learning (background subtraction + blob filter) + detector M1 (YOLO26-seg small, 10 train frames, full resolution); log every run to `reports/phase3/runs.csv`.
5. `scripts/22_prelabel.py`: M1 pre-labels 30 round-2 frames (low conf / oversized → `unsure`); David corrects, records time per frame.
6. Detector v1: learning curve 10/20/40 frames × 2 seeds (mask AP on val), error analysis (crowds, shadows, pole, light phase); decide Phase 4 or round 3.

**Evaluation rules:** 2125 and test never drive decisions (2123 val only); test evaluated once at the end of Phase 4; generalisation = 2123-test vs. 2125-test gap (one setup); 2125 inference for stay durations in Phase 5 is allowed; all scores with bootstrap CIs over frames.

**Done when:** 92 frames labelled and checked, converter in repo, detector v1 + learning curve + error analysis logged; test set untouched.
