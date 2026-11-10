# Decisions

| # | Date | Decision | Rationale |
|---|---|---|---|
| 1 | 22.10.2026 | Topic "Verweildauer von Bienen auf dem Flugbrett" ("Die Türsteher") | Chosen over density/counting model; bees too small (~35–45 px) for pollen/wing/drone topics; distinct from classmates' hotspot and behaviour topics |
| 2 | 22.10.2026 | 3 slides: Intro · Method · Results & Discussion | Prof allows 3 slides; Discussion is graded, so on slide 3 |
| 3 | 22.10.2026 | Lingering = τ from survival analysis; no separate yes/no model (stretch goal only) | Matches registered text; detector is the trained model |
| 4 | 22.10.2026 | Strict scope: dwell time only, no behaviour analysis | Classmates do behaviour; registered description |
| 5 | ~22.10.2026 | Instance segmentation (masks), not boxes; metric mask mAP | Prof's reference image; stable centroid for ROI rule |
| 6 | ~22.10.2026 | Private Git repo (davidsthrm/the-hive-is-real) for code only; `data/`, videos, weights git-ignored | Licence (gated, CC-BY-NC-4.0, 9.29 GB) |
| 7 | ~22.10.2026 | Compute: M4 Pro + Kaggle baseline; Spark optional, cut-off ~20.11. | Spark access uncertain; nothing on critical path depends on it |
| 8 | 22.10.2026 | Video renderer v1 in Phase 4 (debugging), v2 in Phase 6 (demo) | Spot ID switches early; demo covers "Method by Demonstration" |
| 9 | Phase 2 start (date unclear) | One Git branch per phase (e.g. `phase2/data-policy`), PR into `main` at phase end; David runs git commands himself | Control stays with David; Claude's Mac shell could not delete git lock files |
| 10 | 05.11.2026 | D1 A: dwell time only, however the bee moves | Guards patrol, washboarding moves; stillness rule would drop them and add a jitter-dependent second threshold |
| 11 | 05.11.2026 | D2 c: τ estimated from our data (two-process model, Sibly et al. 1990, censoring-aware) + sensitivity analysis over a τ range | No literature value; groups overlap ~10–60 s |
| 12 | 05.11.2026 | D3: re-link on the board where possible; entering the hive ends a stay; returning bee = new stay | Unmarked bees can't be re-identified reliably |
| 13 | 05.11.2026 | D4 b: bees on board at run start kept as "at least" durations (lingering if > τ); excluded from KM curve and τ fit | KM needs stay start |
| 14 | 05.11.2026 | D5 c: lost tracks analysed both as censored and as ended; one hand-annotated clip checks which is closer | Longer stays lost more often → violates KM independence |
| 15 | 05.11.2026 | D6: output = stays, lingering stays, share, per run and per 5-min window (10 clips); stay belongs to window where it starts | Guard numbers change within ~15 min; shorter windows too sparse |
| 16 | 05.11.2026 | ROI v1 (`roi.json`): top includes entrance slit; front = board edge + ~½ bee (20 px 2123 / 30 px 2125); full image width; pole in 2123 stays inside | Avoid flicker at slit; image border = censoring; cutting the pole would split the board |
| 17 | 05.11.2026 | Annotation policy v1 (`docs/annotation_policy_v1.md`), 11 rules, classes `bee` + `bee_crowd`, flags `flying`, `unsure` (`drone`, `dead` if occurring); mask without legs/antennae; on board = mask centroid in ROI | Tested on 5 frames (289 bees, 21 crowd regions); frozen copy because Notion changes |
| 18 | 05.11.2026 | Labelling tool: X-AnyLabeling 4.3.1 + SAM 2.1 Small, local (fallback Label Studio); CVAT dropped; build only project-specific tools (pre-labelling script, track-review tool in Phase 4) | Build vs. buy; CVAT setup cost on Apple Silicon; licence → local only |
| 19 | 05.–06.11.2026 | Split v1 (`splits/split_v1.json`): 92 frames = 40 train / 12 val / 40 test; time blocks with buffer sequences; train+val from 2123 only; test = 2 blocks of 2123 + 20 frames of 2125 | No leakage between near-identical frames; 2125 measures distribution shift; ~650 bees per test subgroup for bootstrap CIs |
| 20 | 05.–06.11.2026 | Labelling rounds: round 1 = 62 frames by hand (all val + test + 10 train); round 2 = 30 train frames pre-labelled by M1, corrected | Automation bias: val/test must not come from the model under test |
| 21 | 05.–06.11.2026 | Tracking ground-truth clips (60 s, in test): 2123 seq 070–071, 2125 seq 007–008 | Most board cells occupied ≥ 30 s |
| 22 | 06.11.2026 | Labelling images = full-res board strips, lossless PNG (2123 y 700–1100, 2125 y 680–1120) | Same pixels as decoded video; no downscaling |
| 23 | 06.11.2026 | One detector improved per round (M1 → v1), not a separate pre-labelling model | Pre-labels improve each round; minutes/frame by hand vs. correcting = slide result |
| 24 | 06.11.2026 | Planned (conditional) external-data experiment A/B/C with Sledevič (2023) dataset (CC BY 4.0, boxes, 7,200 frames, 8 boards), only after detector v1 | Measures what external data is worth; val/test never touched by external data |
| 25 | 06.11.2026 | Training on Kaggle GPU; labelling PNGs + label JSONs uploaded as a **private** Kaggle dataset; NVIDIA Spark = add-on if access comes | Prof. Schutera approved Kaggle compute; Mac (MPS) only for short debug runs; Spark access date unknown |
| 26 | date unclear (from Notion, Phase 2/3 planning) | 2125 never used for model selection, stopping or settings; these come only from the 2123 validation set | Keeps 2125 a clean measure of distribution shift |
| 27 | date unclear (from Notion) | Test set evaluated once, at the end of Phase 4 | Every earlier look makes the final number optimistic |
| 28 | date unclear (from Notion) | Generalisation result = gap between 2123 test and 2125 test; covers one unseen setup only | Only one other setup exists; avoids overclaiming |
| 29 | date unclear (from Notion) | Running the finished model on 2125 for stay durations (Phase 5) is allowed | Using the model, not training or tuning it |
| 30 | date unclear (from Notion) | All scores reported with bootstrap-over-frames confidence intervals | Metrics are distributions (lecture slide 42); ~650 bees per test subgroup |
| 31 | 06.11.2026 | Converter applies a light morphological opening to every mask (removes SAM spikes from legs, wing tips, shadow edges); kernel tested on the 5 tool-test frames, pixels changed per mask reported; dropped or reduced if it eats small/thin bees; recorded as policy v1.1 | Applied equally to all labels; changes what a label is after conversion, so it must be versioned |
| 32 | 05.11.2026 | Phase 3 branch: `phase3/labelling` | Logged in Notion task "Türsteher 3" |
