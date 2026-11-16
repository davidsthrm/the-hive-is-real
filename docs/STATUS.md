# STATUS – as of 16.11.2026

Current state and next steps only. Why things were decided: [decisions.md](decisions.md). Open questions: [open-questions.md](open-questions.md). 15 days to the presentation (01.12.2026), three slides or one page.

## Phases
| Phase | Content | Status |
|---|---|---|
| 0 | Setup (env, HF gate, Kaggle smoke test, repo) | ✅ |
| 1 | Scoping + lingering research (D1–D6) | ✅ 05.11. |
| 2 | Data exploration, ROI v1, annotation policy, tool, split v1 | ✅ merged into `main` |
| 3 | Labelling + detector v1 | 🔄 all 92 frames labelled (label version v1.2); learning curve training runs on Kaggle; then scoring, error analysis, PR |
| 4 | Tracking, renderer v1, track GT, one-time test evaluation | ⏳ |
| 5 | Dwell times + survival analysis, τ | ⏳ |
| 6 | Pass-through vs. lingering + share, renderer v2 | ⏳ |
| 7–9 | Discussion · 3 German slides or one page · Q&A prep · rehearsal (15 min) | ⏳ |

## Where we are (Phase 3)
- **Labels done:** round 1 (62 frames by hand), round 2 (30 frames, pre-labelled by M1 and corrected), 2 wasps removed (v1.2). Train 40 frames / 3,154 bees, val 12 / 752, test 40 / 1,945. Source of truth: `data/labelling_v1.2/`; converted: `data/converted/v1.2_round12_img2/` (decision 60, 61).
- **M1 = the pre-labelling model** (session 1, 11.11.): YOLO26s-seg trained on 10 frames. It did its job (round-2 pre-labels) and is the n10 reference point.
- **Running now (David): Kaggle session 2 = the learning curve**: n10 / n20 / n40 × seeds 0, 1, grey, v1.2 labels, ~2.5–3 h ([setup.md § 4](setup.md)). Weights go to `data/models/session2/`.

## Numbers so far (val: 12 frames, 740 bees, labels v1.2, 95 % bootstrap intervals over frames)
| | AP50 | AP50:95 | F1 at best threshold | board count error, median abs. (62 bees) |
|---|---|---|---|---|
| baseline naive | 0.010 [0.006, 0.015] | 0.002 | 0.056 [0.047, 0.067] | 50.5 |
| baseline tuned | 0.642 [0.583, 0.701] | 0.236 | 0.766 [0.730, 0.799] | 7.0 |
| M1 grey, seed 0 | **0.971 [0.965, 0.983]** | 0.656 | 0.950 [0.936, 0.963] | 1.5 |
| M1 grey, seed 1 | 0.966 [0.952, 0.979] | 0.643 | 0.942 [0.924, 0.958] | 1.0 |
| human ceiling (2 frames) | – | – | 0.968, mask IoU median 0.91 | 0.5 |

Seed spread 0.005 AP50. Sunny is the weaker light phase (grey s0 F1 0.938 vs. 0.960 even). Caveat: `best.pt` and the operating point were both chosen on these frames, so the numbers are slightly optimistic; the independent number is the one-time test at the end of Phase 4. M1 errors: mostly at the front board edge and next to crowds; 13 of 31 missed bees were found with a mask too poor to count. Crowd class vs. grey: grey wins (decision 56). Where the files are: [reports/models/](../reports/models/) (`baseline/`, `human_ceiling/`, `yolo26/eval/m1_prelabel|learning_curve/`, `yolo26/figures/`, `runs.csv`); label and data reports in [reports/phase3/](../reports/phase3/).

## Next steps
1. **David:** finish Kaggle session 2, download into `data/models/session2/`.
2. **Claude (step F):** `24_predict.py` + `22_eval_masks.py --log` for all 6 runs (into `reports/models/yolo26/eval/learning_curve/`); rewrite `25_figures.py` (learning curve: AP50 / F1 with intervals vs. n, baseline and human ceiling as reference lines, overlays of the chosen run); error analysis (front edge, crowds, poor masks, sunny vs. even); **detector v1** = the n40 run chosen on val, no claim smaller than the seed spread (S.44).
3. **David decides** after the curve: round 3 / split v2 or enough ([open questions](open-questions.md)).
4. **Claude (step G):** update every doc, give the commands; David pushes and opens the PR `phase3/labelling` → `main`, then `git checkout main && git pull && git checkout -b phase4/tracking`.

## Phase 4 plan (~18.–24.11., proposal)
1. **Decide first (options + recommendation from Claude):** crowd handling without a crowd class (no censoring / fixed slit-zone polygon / density map from the detections); tracker (Ultralytics 8.4.208: `bytetrack`, `botsort`, `tracktrack`, named explicitly); frame rate (59.94 fps or stride 2); where tracking runs (Mac CPU or Kaggle on the Hugging Face videos); **order of τ and test:** τ is fitted on predicted stays of non-test 2123 sequences and frozen before the test GT is opened (decision 48).
2. **Stay clicker tool** (`scripts/3x_…`): David logs every stay of the val GT clip 2123 seq 064–065 by hand (start/end frame and point, `start_censored`, `end_type`, wasp stays noted), plus 30 s twice blind (Level-3 human ceiling). No model output shown while clicking (S.46).
3. **Tracking + stay extraction** on the val clip: on board = mask centroid in ROI v1; smoothing of in/out flicker; re-linking gap/distance (D3) and D5 variant tuned only on this clip.
4. **Level-3 scorer** ([evaluation_plan.md](evaluation_plan.md)); **renderer v1** (reads saved tracks only; local videos).
5. **Test (once):** David clicks the test stay logs (2123 seq 070–071, 2125 seq 007–008) blind; run on non-test 2123 sequences → fit and freeze τ; then the one-time evaluation: Level 1 on the 40 test frames (`--final-test`, `--conf` from val) and Level 3 on the test clips, all with intervals. 2123-test vs. 2125-test gap = the generalisation result (one setup only).

**Then:** Phase 5 dwell times on all sequences + Kaplan–Meier with censoring, mixture fit, τ sensitivity (~24.–26.11.); Phase 6 share of lingering bees per recording / 5-min window + renderer v2 (~26.–27.11.); Phases 7–9 slides, Q&A, rehearsal (~27.11.–01.12.).

**Phase 3 is done when:** 92 frames labelled and checked, converter in repo, detector v1 + learning curve + error analysis logged, test set untouched.
