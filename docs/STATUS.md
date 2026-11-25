# STATUS – as of 24.11.2026

Current state and next steps only. Why things were decided: [decisions.md](decisions.md). Open questions: [open-questions.md](open-questions.md). 15 days to the presentation (01.12.2026), three slides or one page.

## Phases
| Phase | Content | Status |
|---|---|---|
| 0 | Setup (env, HF gate, Kaggle smoke test, repo) | ✅ |
| 1 | Scoping + lingering research (D1–D6) | ✅ 05.11. |
| 2 | Data exploration, ROI v1, annotation policy, tool, split v1 | ✅ merged into `main` |
| 3 | Labelling + detector v1 | ✅ 16.11.: 92 frames labelled (v1.2), learning curve, detector v1 = `y26s_l12_n40_s0` (val AP50 0.984), PR into `main` |
| 4 | Tracking, renderer v1, track GT, one-time test evaluation | ⏳ |
| 5 | Dwell times + survival analysis, τ | ⏳ |
| 6 | Pass-through vs. lingering + share, renderer v2 | ⏳ |
| 7–9 | Discussion · 3 German slides or one page · Q&A prep · rehearsal (15 min) | ⏳ |

## Phase 3 result (done 16.11.)
- **Labels:** 92 frames, 5,851 bees, 408 crowd regions; round 1 by hand (62), round 2 pre-labelled by M1 and corrected (30); label version v1.2 (2 wasps removed). Source of truth `data/labelling_v1.2/`, conversion `data/converted/v1.2_round12_img2/`.
- **Detector v1 = `y26s_l12_n40_s0`** (YOLO26s-seg, 40 train frames, decision 63), weights `data/models/session2/`. Learning curve and charts: `reports/models/yolo26/eval/learning_curve/`, `reports/models/yolo26/figures/learning_curve/` (`learning_curve_val.png`, `scores_val.png`, `pr_val.png`, `training_curves.png`, overlays local).

## Numbers (val: 12 frames, 740 bees, labels v1.2, 95 % bootstrap intervals over frames)
| | AP50 | AP50:95 | F1 at best threshold | board count error, median abs. |
|---|---|---|---|---|
| baseline tuned (no learning) | 0.642 [0.583, 0.701] | 0.236 | 0.766 [0.730, 0.799] | 7.0 |
| YOLO26s, 10 frames (seed 0 / 1) | 0.971 / 0.967 | 0.656 / 0.641 | 0.950 / 0.947 | 1.5 / 1.0 |
| YOLO26s, 20 frames | 0.978 / 0.972 | 0.646 / 0.636 | 0.955 / 0.959 | 2.0 / 1.5 |
| **YOLO26s, 40 frames = detector v1 (seed 0)** | **0.984 [0.980, 0.989]** / 0.977 | 0.648 / 0.637 | 0.957 [0.943, 0.968] / 0.959 | 2.0 / 1.0 |
| human ceiling (2 frames) | – | – | 0.968 (v1 on the same 2 frames: 0.962) | 0.5 |

Learning curve: n40 − n10 AP50 +0.012 [+0.002, +0.017] (seed 0), +0.010 [−0.002, +0.019] (seed 1), mostly in sunny frames; outlines (AP50:95) do not improve. Detection is close to the human ceiling. Errors of v1 (overlays): 41 false alarms (15 next to crowds, 9 at the front edge, 26 of 41 in sunny frames), 23 missed (9 front edge, 5 next to crowds; 10 found with a mask too poor to count). Caveat: `best.pt` and the operating point were chosen on these frames; the independent number is the one-time test (end of Phase 4). Every model also detects wasps as bees.

## Presentation frame (24.11., decision 64)
- Design system "Die Türsteher" for the three PowerPoint slides, in the repo under `design/` + `config/design_system.json` (decision 67; the claude.ai artifact is only a viewer), and the hand-off file [presentation_brief.md](presentation_brief.md): frame, 9 stations, number ledger with slots for every result of Phases 4–6. David builds the slides in Claude Design; fill the ledger at the end of each phase.
- Hexagons (decision 66): story bar as a comb row, two background hexagons, Intro panel as a comb tip, HexImage for bee close-ups; design system updated.
- Visuals (decision 65): all drawing scripts use `src/tuersteher/style.py` (tokens in `config/design_system.json`); `scripts/04_check_style.py` is clean. **David:** install IBM Plex Sans ([setup.md](setup.md)) and re-run `scripts/25_figures.py` on the Mac so the PNGs under `reports/` get the new colours (the overlay and image scripts were tested on synthetic images only; the dataset is not in the cloud container).

## Next steps
1. **David:** merge the PR `phase3/labelling` → `main` on GitHub, then `git checkout main && git pull && git checkout -b phase4/tracking`.
2. **David decides** (open questions, Claude's recommendation): round 3 → no; model comparison side track → yes, small and on Kaggle in parallel.
3. **Claude, Phase 4 step 1:** the five decisions below, each with options + recommendation.

## Phase 4 plan (~17.–24.11., proposal)
1. **Decide first (options + recommendation from Claude):** crowd handling without a crowd class (no censoring / fixed slit-zone polygon / density map from the detections); tracker (Ultralytics 8.4.208: `bytetrack`, `botsort`, `tracktrack`, named explicitly); frame rate (59.94 fps or stride 2); where tracking runs (Mac CPU or Kaggle on the Hugging Face videos); **order of τ and test:** τ is fitted on predicted stays of non-test 2123 sequences and frozen before the test GT is opened (decision 48).
2. **Stay clicker tool** (`scripts/3x_…`): David logs every stay of the val GT clip 2123 seq 064–065 by hand (start/end frame and point, `start_censored`, `end_type`, wasp stays noted), plus 30 s twice blind (Level-3 human ceiling). No model output shown while clicking (S.46).
3. **Tracking + stay extraction** on the val clip: on board = mask centroid in ROI v1; smoothing of in/out flicker; re-linking gap/distance (D3) and D5 variant tuned only on this clip.
4. **Level-3 scorer** ([evaluation_plan.md](evaluation_plan.md)); **renderer v1** (reads saved tracks only; local videos).
5. **Test (once):** David clicks the test stay logs (2123 seq 070–071, 2125 seq 007–008) blind; run on non-test 2123 sequences → fit and freeze τ; then the one-time evaluation: Level 1 on the 40 test frames (`--final-test`, `--conf` from val) and Level 3 on the test clips, all with intervals. 2123-test vs. 2125-test gap = the generalisation result (one setup only).

**Side track (parallel, Kaggle runs unattended): model comparison for the Method slide and the Q&A "why YOLO26?"** – one notebook session with the same data (n40, v1.2, val only, 2 seeds each): YOLOv8s-seg and YOLO11s-seg (same Ultralytics, same settings: answers "why the newest YOLO"), YOLO26s without augmentation, YOLO26s with the crowd class at n40; zero-shot SAM 3 with the text prompt "bee" on the 12 val frames (no training; feasibility first: weights access, licence, CPU time); external data only after Prof. Schutera agrees (decision 24). Cost: ~4–5 h Kaggle GPU (unattended), ~0.5–1 day Claude (notebook config, scoring, one comparison chart). Rule: no claim smaller than the seed spread (S.44); it does not block Phase 4.

**Then:** Phase 5 dwell times on all sequences + Kaplan–Meier with censoring, mixture fit, τ sensitivity (~24.–26.11.); Phase 6 share of lingering bees per recording / 5-min window + renderer v2 (~26.–27.11.); Phases 7–9 slides, Q&A prep (incl. "why YOLO26?": segmentation masks for the on-board centroid, one pinned package with trackers, small-data fine-tuning in 15–40 min on a free T4, plus the comparison numbers; AGPL-3.0), rehearsal (~27.11.–01.12.).

**Phase 3 done (16.11.):** 92 frames labelled and checked, converter in repo, detector v1 + learning curve + error analysis logged, test set untouched.
