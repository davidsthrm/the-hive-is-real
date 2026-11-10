# STATUS – as of 06.11.2026

## Phase overview
| Phase | Content | Status |
|---|---|---|
| 0 | Setup (env, HF gate, Kaggle smoke test, repo) | ✅ |
| 1 | Scoping + lingering research (D1–D7) | ✅ 05.11. |
| 2 | Data exploration, ROI v1, annotation policy v1, tool, split v1 | ✅ PR merged into `main` |
| 3 | Labelling + detector v1 | 🔄 round 1 done |
| 4 | Tracking, renderer v1, track GT, one-time test evaluation | ⏳ |
| 5 | Dwell times + survival analysis, τ | ⏳ |
| 6 | Pass-through vs. lingering + share, renderer v2 | ⏳ |
| 7–9 | Discussion · German slides · rehearsal → 01.12.2026 | ⏳ |

## Recently completed
- Round 1 (62 frames: 12 val, 40 test, 10 train, by hand in X-AnyLabeling + SAM 2.1): 38 labelled as of 10.11. morning, remaining 24 (val/test of 2123 seq 052–070, 9 frames of 2125) to be finished 10.11. ~5 min/frame by hand.
- Split v1 (92 frames), ROI v1, annotation policy v1, crowding proxy (r = 0.71 vs. hand labels on 5 frames), tracking clips chosen.
- External-data experiment designed (conditional).

## Next steps (Phase 3, Notion page "Türsteher 3", branch `phase3/labelling`)
1. `scripts/20_convert_labels.py`: X-AnyLabeling JSON (source of truth) → COCO (with flags, `iscrowd` for `bee_crowd`) + YOLO-seg; overlaps resolved per rule 6; light morphological opening per mask (decision 31, kernel tested on the 5 tool-test frames, changed pixels reported → policy v1.1).
2. Label check report (missing labels, unknown classes, masks < ⅓ bee, overlaps > 20 %, masks in plate hole, bees per frame per split) → David reviews flagged cases (~15 min).
3. Training on Kaggle (decided 06.11., Prof approved): PNGs + labels as a private Kaggle dataset, private notebook; Mac only for quick debug runs; Spark = add-on.
4. Baseline without learning (background subtraction + blob filter) + detector M1 (YOLO26-seg small, 10 train frames, full resolution); log every run to `reports/phase3/runs.csv`.
5. `scripts/21_prelabel.py`: M1 pre-labels 30 round-2 frames (low conf / oversized → `unsure`); David corrects, records time per frame.
6. Detector v1: learning curve 10/20/40 frames × 2 seeds (mask AP on val), error analysis (crowds, shadows, pole, light phase); decide Phase 4 or round 3.

**Evaluation rules:** 2125 and test never drive decisions (2123 val only); test evaluated once at the end of Phase 4; generalisation = 2123-test vs. 2125-test gap (one setup); 2125 inference for stay durations in Phase 5 is allowed; all scores with bootstrap CIs over frames.

**Done when:** 92 frames labelled and checked, converter in repo, detector v1 + learning curve + error analysis logged; test set untouched.
