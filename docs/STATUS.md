# STATUS – as of 16.11.2026

Current state and next steps only. Why things were decided: [decisions.md](decisions.md). Open questions: [open-questions.md](open-questions.md). 15 days to the presentation (01.12.2026), three slides or one page.

## Phases
| Phase | Content | Status |
|---|---|---|
| 0 | Setup (env, HF gate, Kaggle smoke test, repo) | ✅ |
| 1 | Scoping + lingering research (D1–D6) | ✅ 05.11. |
| 2 | Data exploration, ROI v1, annotation policy, tool, split v1 | ✅ merged into `main` |
| 3 | Labelling + detector v1 | ✅ 16.11.: 92 frames labelled (v1.2), learning curve, detector v1 = `y26s_l12_n40_s0` (val AP50 0.984), PR into `main` |
| 4 | Tracking, renderer v1, track GT, one-time test evaluation | 🔄 started 16.11. (branch `phase4/tracking`, scope decision 64); freeze 19.11., one-time test 20.11. (decision 66) |
| 5 | Dwell times + survival analysis, τ | ⏳ 18.–22.11. (τ fit before the freeze, decision 66) |
| 6 | Pass-through vs. lingering + share, renderer v2 | ⏳ 21.–23.11. |
| 7–9 | Discussion · 3 German slides or one page · Q&A prep · rehearsal (15 min) | ⏳ done by 25.11.; rehearsal 26.–30.11. |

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

## Schedule (replanned 16.11., decision 66): all work done by 25.11., rehearsal after
| Date | Work |
|---|---|
| Mo 16.11. | ✅ frame rate, where tracking runs, crowd rule decided (decision 67); ✅ stay clicker built + self-tested; comparison notebook groups A / B ready (David uploads 2 zips, starts) |
| Di 17.11. | David clicks the val clip (2123 seq 064–065); tracking + stay extraction on val |
| Mi 18.11. | Blind re-click of 30 s; review tracks, choose D5 variant; Level-3 scorer; bulk tracking on the 2123 sequences outside the test blocks |
| Do 19.11. | Tracker × detector grid; τ fit on predicted non-test stays; comparison side track stops (unfinished variants are dropped); **freeze** + commit |
| Fr 20.11. | David clicks both test clips; one-time test scoring; Intro + Method slides reviewed |
| Sa 21.–So 22.11. | Kaplan–Meier with censoring, mixture fit, τ sensitivity, 2125 stays; Phase 6 share per 5-min window, renderer v2 |
| Mo 23.–Di 24.11. | Discussion; Results & Discussion slide |
| Mi 25.11. | Everything done (slides final) |
| Do 26.–Mo 30.11. | Rehearsal runs, Q&A prep; presentation Di 01.12. |

Why Phase 5 starts before the test: τ is on the freeze list (decision 48), so it has to be fitted on predicted non-test stays before the freeze, not after the test.

## Next session (17.11.)
- **David:** click the val clip (`scripts/30_stay_clicker.py`, [how-to](stay_protocol_v1.md)); Kaggle comparison groups A and B; v6 download; SAM 3 access request.
- **Claude (does not wait for the stay GT):** tracking + stay extraction on the val clip (detector v1, full fps, Mac CPU, decision 67), renderer v1 for track review; external data v6 → SAM box masks notebook; SAM 3 zero-shot notebook once access is granted. The stay GT is needed only to score and tune (re-linking, k/d, D5).

## Phase 4 plan (from 16.11., decision 64: product first, comparison in parallel)
**Main track (Claude builds, David clicks):**
1. ✅ 16.11. **Stay clicking tool** (`scripts/30_stay_clicker.py`, local web app, one bee at a time, decision 68; `--self-test` + browser run pass; protocol and how-to: [stay_protocol_v1.md](stay_protocol_v1.md); blind 30 s = seq 064, seconds 0–30): plays the val clip 2123 seq 064–065 as one 60 s timeline (sequences 15–89 of 2123 are contiguous), frames only, no model output (S.46), ROI drawn for orientation. Per stay: click the bee at start and at end (frame + x, y), end type key, flags. Output `data/ground_truth/stays_<clip>.csv` (track ground truth never leaves the Mac). **Crowd protocol:** a bee that disappears into a crowd and cannot be followed ends with `end_type = into_crowd` (right-censored); a bee that comes out of a crowd starts with `start_censored = crowd` (left-censored); a bee you can follow through the crowd is one stay; bees that stay inside a crowd for the whole clip are not logged (not scorable); bees on the board at clip start / end are censored the same way; wasps are logged with flag `wasp`. Plus 30 s logged twice blind (Level-3 human ceiling).
2. **Tracking + stay extraction** on the val clip: detector v1 + Ultralytics tracker, on board = mask centroid in ROI v1, flicker smoothing, re-linking (D3), D5 variant, and the same crowd rule as the protocol (a track lost next to a crowd → censored).
3. **Level-3 scorer** (stay matching, dwell-time error, lingering PR/F1 at a provisional τ, share error) + **renderer v1** (saved tracks only, local video).
4. **Tracker × detector grid** on the val clip (e.g. ByteTrack / BoT-SORT / TrackTrack × v1 / YOLOv8 / best comparison model), choose by Level-3 metrics; differences inside the bootstrap interval are not claims.
5. **Freeze, then test once** (checklist below).

**Side track (parallel, Kaggle unattended):** detector comparison, shortlist in decision 64 (~9 variants × 2 seeds, n40, val only; ~9–10 GPU h = 2 sessions): proof for greying (crowd class, crowds not marked), why YOLO26 (YOLOv8s, YOLO11s, sizes n/m), augmentation off, external data (train only; SAM box → mask), SAM 3 zero-shot (feasibility first). Done before the freeze.
- **Ready (16.11.):** `notebooks/compare_detectors.ipynb`, group A = YOLOv8s / YOLO11s / YOLO26n / YOLO26m (≈ 5 h T4), group B = YOLO26s crowd class / crowds not marked / no augmentation (≈ 4 h), 2 seeds each, seed 0 of every variant first, 11 h time guard; debug run of both groups passed on the Mac. David: add `data/kaggle_upload/v1.2_round12_img2_{crowdclass,nocrowd}.zip` as a new version of the Kaggle dataset `tuersteher-trainval-v12` (keep the existing file; steps in setup.md §4), run the notebook with `GROUP = "A"` and `"B"`.
- **Waiting for David:** SAM 3 access (`facebook/sam3`, requested by David, decision 68); external data: local copy is v4 (labels before the v5 correction); David downloads v6 into `data/external/detection_v6/` (16.11.); box → mask model (recommendation SAM 2.1-b). Details in [open-questions.md](open-questions.md).

**Decided 16.11. (decision 67):** full 59.94 fps; tracking on the Mac CPU (0.077 s/frame, ≈ 3.7 h for everything); crowd rule = neighbour rule (≥ k other masks within d of the first/last centroid, k = 2, d = 1 bee length to start, set on val only).

**Freeze before the test (nothing below may change after the test GT is opened):** detector (weights file + sha256) and its operating confidence from val; predict settings (imgsz, NMS IoU, conf floor, max_det); tracker + its config file; frame rate; on-board rule (ROI v1, centroid), flicker smoothing, re-linking gap/distance, D5 variant, crowd rule; stay extraction and censoring rules; τ (fitted on predicted stays of the non-test 2123 sequences, decision 48); Level-3 matching parameters (spatial gate, tIoU threshold); the clicking protocol (David clicks the test clips 2123 seq 070–071 and 2125 seq 007–008 with exactly the val protocol, without model output); the git commit of the code, written into `reports/phase4/test_access.log`. The comparison side track must be finished (any later model choice would use the test).

**Then:** Phase 5 dwell times on all sequences + Kaplan–Meier with censoring, mixture fit, τ sensitivity (the τ fit on predicted non-test 2123 stays must come before the freeze, 18.–19.11.; Kaplan–Meier, mixture fit with 2125 and τ sensitivity 21.–22.11.); Phase 6 share of lingering bees per recording / 5-min window + renderer v2 (21.–23.11.); Phases 7–9 slides, Q&A prep (incl. "why YOLO26?": segmentation masks for the on-board centroid, one pinned package with trackers, small-data fine-tuning in 15–40 min on a free T4, plus the comparison numbers; AGPL-3.0), rehearsal (26.–30.11.); Discussion and slides done by 25.11..

**Phase 3 done (16.11.):** 92 frames labelled and checked, converter in repo, detector v1 + learning curve + error analysis logged, test set untouched.
