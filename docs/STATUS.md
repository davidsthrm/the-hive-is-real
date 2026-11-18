# STATUS – as of 17.11.2026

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
| Di 17.11. | David clicks V1, V2 (val), then test clips (decision 69); tracking + stay extraction on val |
| Mi 18.11. | David: V1-blind (seq 064) + test clips; review tracks, choose D5 variant; Level-3 scorer; bulk tracking on the 2123 sequences outside the test blocks |
| Do 19.11. | Tracker × detector grid; τ fit on predicted non-test stays; comparison side track stops (unfinished variants are dropped); **freeze** + commit |
| Fr 20.11. | David finishes any test clip still open (T1, T2, T3); one-time test scoring; Intro + Method slides reviewed |
| Sa 21.–So 22.11. | Kaplan–Meier with censoring, mixture fit, τ sensitivity, 2125 stays; Phase 6 share per 5-min window, renderer v2 |
| Mo 23.–Di 24.11. | Discussion; Results & Discussion slide |
| Mi 25.11. | Everything done (slides final) |
| Do 26.–Mo 30.11. | Rehearsal runs, Q&A prep; presentation Di 01.12. |

Why Phase 5 starts before the test: τ is on the freeze list (decision 48), so it has to be fitted on predicted non-test stays before the freeze, not after the test.

## Today (17.11.)
- **Detector comparison done** (groups A + B, 14 runs, none failed; weights `data/models/session3/`, hashes checked; scored on val, logged in `runs.csv`): **no variant beats detector v1.** All AP50 differences to v1 (same seed, paired) lie within v1's own seed spread (0.007): YOLOv8s, YOLO11s, YOLO26n/m, crowd class, crowds not marked. Only **no augmentation** is worse, in outline quality (AP50:95 −0.021 / −0.020, both seeds, intervals exclude 0). Crowd handling shows no effect at Level 1 because crowd regions are ignore regions there; its effect is a tracking question. Table + chart: `reports/phase4/comparison/` (`scripts/35_compare_detectors.py`). → Detector v1 stays (recommendation; nothing to decide unless the external-data or SAM 3 variant wins).
- **External data (decision 70):** two stages, box → mask tool by measurement. **SAM 2.1-b box → mask on our val bees: median mask IoU 0.879 with the hand masks** (p10 0.776; 99.9 % ≥ 0.5; human re-label 0.91, detector v1 0.84), 1.3 s/frame on the Mac CPU → the masks for ~2,000 v6 frames can be made locally (~45 min), no Kaggle needed. SAM 3 box test follows once its weights are downloaded. v6 sits in `data/external/Labeled dataset for bee detection and direction estimation on beehive landing boards/` (the v4 copy `data/external/detection/` is gone); v6's `segmentation/` is single-bee crops with direction triangles, not masks.
- **SAM 3:** access granted, `sam3.pt` downloading to `data/models/sam3/`. Text mode needs `timm` + Ultralytics' CLIP in `.venv` (install was blocked for the agent; David runs it, command in the session summary).
- **Main track built (scripts 31–36):** `31_detect_video.py` (detector → per-frame cache; detector v1 p50 0.076 s/frame, p90 0.083, p99 0.100, CPU, batch 1, seq 063), `32_track.py` (any Ultralytics tracker over the cache, buffer in seconds, GMC off), `33_stays.py` (on-board runs, flicker, unambiguous re-linking, crowd neighbour rule, D5 `lost`), `34_render.py` (renderer v1), `36_eval_stays.py` (Level-3 scorer; self-test 11/11). V1 and V2 detected (all 6 sequences: p50 0.075–0.078 s/frame) and tracked (ByteTrack, TrackTrack). V2 (sunny) fragments as badly: TrackTrack 2,154 IDs / 2,292 stays in 90 s (median 0.95 s), ByteTrack 6,283 stays.
- **First tracking look (no GT yet), V1 90 s:** ByteTrack defaults 4,237 track IDs / 5,496 stays, TrackTrack 1,859 IDs / 1,875 stays (median 1.5 s): far too many short stays. Stationary bees keep their ID in the render; the fragments come from association in dense areas, not from short buffers. The crowd rule at k = 2, d = 40 px fires on most open ends (median 4 detections within 40 px). → Tracker thresholds, k/d/neighbour confidence, flicker and re-linking get set on V1/V2 with the Level-3 scorer once David's clicks exist.

- **External pretraining + box models, group D 26s (Kaggle, 17./18.11., 46 T4 min; scored 18.11.):** box-only YOLO26s detect models, scored against our labels as boxes (`--gt v1.2_round12_img2_boxes`) next to the fair reference **v1's own boxes** (`24_predict.py --as-boxes`). AP50 (seeds 0 / 1): v1 boxes 0.976 / 0.969, box model 0.971 / 0.976, + v6 pretrain 0.979 / 0.978 → finding bees: no difference (all paired AP50 intervals include 0). Box tightness (AP50:95): v1 boxes 0.594 / 0.609, box model 0.619 / 0.648, + v6 0.634 / 0.671; box models draw tighter boxes than v1's box head (+0.025 / +0.038, intervals exclude 0, larger than the seed spread), v6 adds +0.015 / +0.024 over the box model (inside the box model's own seed spread 0.029 → no claim). v6 only (original hand-checked boxes, none of our labels): AP50 0.956, F1 0.911 (the mask version: 0.911 / 0.878). Box tightness does not matter for the pipeline (centroid within 5.6 px, decision 71). Reports `reports/models/yolo26/eval/boxes/`.
- **External pretraining, group C 26s (Kaggle, 17.11., 73 T4 min: stage 1 30 + stage 2 2 × 21; scored 18.11.):** YOLO26s pretrained 3 epochs on Sledevič v6 (SAM 2.1-b masks), then the v1 recipe on n40: **AP50 0.982 / 0.982, F1 0.960 / 0.963, AP50:95 0.653 / 0.643** (seeds 0 / 1). Paired to v1 of the same seed: AP50 −0.002 [−0.006, +0.008] / +0.005 [−0.002, +0.015], AP50:95 +0.005 / +0.006, all intervals include 0 and lie inside v1's seed spread → **no claim, detector v1 stays.** Stage 1 alone (v6 only, none of our labels): AP50 0.911, F1 0.878, recall 0.84 (118 of 740 bees missed): below 10 own frames (0.969) and below SAM 3 zero-shot. Weights `data/models/session4/` (hashes checked), reports `reports/models/yolo26/eval/external/`, rows in `runs.csv`, charts rebuilt. Real time ≈ 0.5 × the estimate.
- **Afternoon 17.11. (David: models focus here, stay clicking in another session):** all-models chart `reports/phase4/comparison/all_models_val.png` (every detector so far, AP50 / F1 / AP50:95, both seeds). Boxes vs. masks: on 3,877 hand-labelled bees box centre ≤ 5.6 px from the mask centroid, on-board decision never differs → box models are valid for the pipeline (decision 71). External data: all 6,644 v6 frames with bees → SAM 2.1-b masks (running on MPS, ~70 min) + boxes; our n40 as boxes; Kaggle notebook `notebooks/external_pretrain.ipynb` (C = masks, D = boxes; 26s, 26n, 26m, 11s, 8s). **YOLOE-26s zero-shot: AP50 0.225, F1 0.40** (below the baseline). Renderer `--draw boxes|both`. SAM 3 weights still downloading (slow).

- **All-models table (17.11.):** `reports/phase4/comparison/all_models_table_val.png` + Markdown in `comparison_val.md` (every model, AP50, AP50:95, P, R, F1, mask IoU, board-count error, params, train min, s/frame). Kaggle: `external_pretrain.ipynb` group C 26s done (see below). Open for David: metric priorities and targets (open-questions, recommendation written).
- **SAM 3 + tidy-up (17.11.):** SAM 3 zero-shot at 1008 px AP50 0.958 / F1 0.938, outlines better than v1 (AP50:95 0.688 vs 0.648) but 20× slower; SAM 3 box masks worse than SAM 2.1-b (0.828 vs 0.879), so decision 70 stands. Chart updated with all zero-shot points. `data/` tidied (decision 72): debug outputs, full-size v6 copies and unused v6 subsets deleted, v1.1 versions moved to `data/archive/`; 30 → 23 GB.

## Next (18.11.)
- **David:** finish V1/V2 clicks, then V1-blind + test clips; look at the render `reports/phase4/render/V1_…tracktrack_b1s_0-20s.mp4`; install the SAM 3 packages; answer: v6 frame count (rec. ~2,000) and which detectors get external pretraining.
- **David:** upload `data/kaggle_upload/external_v6.zip` + `v1.2_round12_img2_boxes.zip` (new version of `tuersteher-trainval-v12`), then run `notebooks/external_pretrain.ipynb` **step by step** (David 17.11.: one model per session via `ONLY`, check the GPU quota after each). T4 hours per model, rescaled 18.11. with the measured C 26s run (1.2 h incl. stage 1; the first estimate was 2.5 h): group C 26s 1.2 (done), 26n ~0.9, 26m ~1.5, 11s ~0.7, 8s ~0.6; group D 26s ~1.5, 26n ~1.0, 26m ~1.9, 11s ~0.9, 8s ~0.7 (training only; add ~10 min per session for install and data copy). Suggested order: C 26s → D 26s → C 26n → C 26m → D 26n …; stop when the quota or the freeze (19.11.) is reached.
- **Claude:** Level-3 tuning on V1/V2 (tracker × thresholds, k/d, re-linking, D5) as soon as clicks exist; SAM 3 box test + zero-shot; v6 → masks (SAM 2.1-b unless SAM 3 is clearly better) + Kaggle notebook for pretrain + fine-tune; bulk detection on the non-test 2123 sequences for the τ fit.

## Stay GT and scoring (18.11., decision 78)
- **Clips:** V1 val 0–30 s (148 bees, nearly done), T1 2123 070–071 and T3 2125 007–008 (60 s, test, clicked before the freeze, read only at the one-time test), blind V1b = V1 0–10 s. Clicker: column mode, "is this #n again?".
- **First Level-3 numbers on V1 0–30 s (detector v1 + ByteTrack, untuned):** 148 GT stays vs 1,786 predicted stays (fragmentation median 20); mostly tracked 26 %; lingering share true 0.65 vs predicted 0.04: track losses, not detection, drive the share error. Slit band: 23 of 42 GT stays matched with tIoU ≥ 0.5, open board 18 of 23.
- **Metrics (proposed, David to confirm):** HOTA/IDF1/MOTA need per-frame GT → not computable; tracking on the stay interval (mostly tracked, fragmentation, start/end error) + Level 3 as planned ([evaluation plan](method/evaluation_plan.md)).

## Phase 4 plan (from 16.11., decision 64: product first, comparison in parallel)
**Main track (Claude builds, David clicks):**
1. ✅ 16.11./17.11. **Stay clicking tool** (`scripts/30_stay_clicker.py`, local web app with a start page over all clips, workflow mark → follow in batches (mouse or jumps) → new bees → check, decisions 68, 69, 73–75; `--self-test` + browser run pass): frames only, no model output (S.46); protocol v1 (frozen 17.11.) and how-to: [stay_protocol_v1.md](method/stay_protocol_v1.md). **Clips** (first plan `config/gt_clips_v1.json`, decision 69; **replaced by v2, decision 78**, see above): val V1 2123 063–065 (90 s, even), V2 026–028 (90 s, sunny); test T1 2123 068–071 (120 s, even), T3 2125 007–010 (120 s), T2 2123 031–033 (90 s, sunny); V1-blind = seq 064 inside V1, pass 2, another day. Val answers in `data/ground_truth/`, test answers in `data/ground_truth/test/` (nobody reads them before the freeze). David: ≥ 6 h on 17.–18.11., about 14–17 h for all.
2. 🔄 17.11. built (scripts 31–33), tuning open: **Tracking + stay extraction** on the val clip: detector v1 + Ultralytics tracker, on board = mask centroid in ROI v1, flicker smoothing, re-linking (D3), D5 variant, and the same crowd rule as the protocol (a track lost next to a crowd → censored).
3. 🔄 17.11. scorer + renderer v1 built (scripts 36, 34): **Level-3 scorer** (stay matching, dwell-time error, lingering PR/F1 at a provisional τ, share error) + **renderer v1** (saved tracks only, local video).
4. **Tracker × detector grid** on the val clip (e.g. ByteTrack / BoT-SORT / TrackTrack × v1 / YOLOv8 / best comparison model), choose by Level-3 metrics; differences inside the bootstrap interval are not claims.
5. **Freeze, then test once** (checklist below).

**Side track (parallel, Kaggle unattended):** detector comparison, shortlist in decision 64 (~9 variants × 2 seeds, n40, val only; ~9–10 GPU h = 2 sessions): proof for greying (crowd class, crowds not marked), why YOLO26 (YOLOv8s, YOLO11s, sizes n/m), augmentation off, external data (train only; SAM box → mask), SAM 3 zero-shot (feasibility first). Done before the freeze.
- **Ready (16.11.):** `notebooks/compare_detectors.ipynb`, group A = YOLOv8s / YOLO11s / YOLO26n / YOLO26m (≈ 5 h T4), group B = YOLO26s crowd class / crowds not marked / no augmentation (≈ 4 h), 2 seeds each, seed 0 of every variant first, 11 h time guard; debug run of both groups passed on the Mac. David: add `data/kaggle_upload/v1.2_round12_img2_{crowdclass,nocrowd}.zip` as a new version of the Kaggle dataset `tuersteher-trainval-v12` (keep the existing file; steps in setup.md §4), run the notebook with `GROUP = "A"` and `"B"`.
- **Waiting for David:** SAM 3 access (`facebook/sam3`, requested by David, decision 68); external data: local copy is v4 (labels before the v5 correction); David downloads v6 into `data/external/detection_v6/` (16.11.); box → mask model (recommendation SAM 2.1-b). Details in [open-questions.md](open-questions.md).

**Decided 16.11. (decision 67):** full 59.94 fps; tracking on the Mac CPU (0.077 s/frame, ≈ 3.7 h for everything); crowd rule = neighbour rule (≥ k other masks within d of the first/last centroid, k = 2, d = 1 bee length to start, set on val only).

**Freeze before the test (nothing below may change after the test GT is opened):** detector (weights file + sha256) and its operating confidence from val; predict settings (imgsz, NMS IoU, conf floor, max_det); tracker + its config file; frame rate; on-board rule (ROI v1, centroid), flicker smoothing, re-linking gap/distance, D5 variant, crowd rule; stay extraction and censoring rules; τ (fitted on predicted stays of the non-test 2123 sequences, decision 48); Level-3 matching parameters (spatial gate, tIoU threshold); the clicking protocol (frozen 17.11., decision 69: the test clips T1, T2, T3 are clicked with exactly the val protocol, without model output, and read only at the one-time test); the git commit of the code, written into `reports/phase4/test_access.log`. The comparison side track must be finished (any later model choice would use the test).

**Then:** Phase 5 dwell times on all sequences + Kaplan–Meier with censoring, mixture fit, τ sensitivity (the τ fit on predicted non-test 2123 stays must come before the freeze, 18.–19.11.; Kaplan–Meier, mixture fit with 2125 and τ sensitivity 21.–22.11.); Phase 6 share of lingering bees per recording / 5-min window + renderer v2 (21.–23.11.); Phases 7–9 slides, Q&A prep (incl. "why YOLO26?": segmentation masks for the on-board centroid, one pinned package with trackers, small-data fine-tuning in 15–40 min on a free T4, plus the comparison numbers; AGPL-3.0), rehearsal (26.–30.11.); Discussion and slides done by 25.11..

**Phase 3 done (16.11.):** 92 frames labelled and checked, converter in repo, detector v1 + learning curve + error analysis logged, test set untouched.
