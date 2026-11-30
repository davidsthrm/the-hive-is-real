# reports/ – what the scripts produced

Folders follow the pipeline: **dataset → detector → tracking → survival (τ) → share**, plus the one-time **test**, the **slides** visuals, and an **archive** of what was tried and dropped. Everything here is written by a script and never edited by hand; what the numbers mean is in `docs/` (written by hand). Numbers only in Git; every image, video and track file is local (dataset pixels, licence CC-BY-NC-4.0). The headline numbers with intervals and their explanations are in [docs/results/README.md](../docs/results/README.md); this page only says where the files are.

| folder | what is in it | the file to open first | made by |
|---|---|---|---|
| `dataset/overview/` | what the 96 clips look like | `dataset_overview.md` | 01, 03 |
| `dataset/exploration/` | board crops, policy examples, sample clips (local images) | `crops_index.csv` | 10, 12 |
| `dataset/split/` | crowding per frame and the frozen frame list of split v1 | `frames_v1.csv` | 13–15 |
| `dataset/roi/` | landing-board border proposals (final ROI: `config/roi.json`) | `roi_candidates.json` | 11 |
| `dataset/facts/` | descriptive facts after the test: 2123 vs. 2125 (density, traffic, bee size), crowding vs. accuracy, hand-label effort, split leak | `facts.md` | 54 `--final-test` |
| `dataset/labels/` | label version v1.2, conversion reports, label checks, pre-labelling round 2 | `labels_v1.2.md` | 16, 20, 21, 24, 26, 27 |
| `detector/<model>/eval/` | Level-1 scores per model (AP50, F1, board count, 95 % intervals); `yolo26/eval/learning_curve/y26s_l12_n40_s0_val.json` = detector v1 on val; `*/eval/final_test/` = the one-time test | `yolo26/eval/learning_curve/` | 22, 23 |
| `detector/runs.csv` | every training run (config, split, seed, metrics) | | 22 `--log` |
| `detector/comparison/` | every detector variant against v1 (all tied or worse) | `comparison_val.md` | 35, 39 |
| `detector/speed/` | CPU time per frame (p50/p90/p99) | `speed.md` | 39 |
| `detector/sam_box_to_mask/` | can SAM turn boxes into masks? (side test) | `box_to_mask_sam3_val.md` | 37 |
| `tracking/final_race/` | **the tracker decision:** every candidate vs. P1, paired (P1 wins, decision 93) | `summary.md` | 36i |
| `tracking/final_race_C3/` | the race rerun with the stay typing of decision 115, τ 4.5 s, headline share, plus four off-the-shelf trackers (30.11., val): P1 closest on the share (none better beyond the paired interval), CoTracker3-motion +0.035 F1 [+0.002, +0.069] | `summary.md` | 36i `--stay-args … --share-key km_known_diff --with-raw --out-name final_race_C3` |
| `tracking/search_V1/` | how P1 was found: tracker tables, the ladder, the race of cuts | `trackers.csv`, `ladder/` | 36c |
| `tracking/naive_baseline/` | Level-3 baseline on V1 (val): ByteTrack defaults, no stitching, no crowd rule; track end = stay end vs. censored | `V1__naive_bytetrack_default_ended.json` | 33, 36 |
| `tracking/attempts_v2/` | after the test, on V1 + TR01–TR03: contact cuts, identity-aware relinking, appearance in the association, slit end rules (decisions 103–107); none beats P1 | `summary.md` | 36n, 36m |
| `tracking/failure_modes/` | where P1 fails, per bee-frame (ID switch 27 %, occlusion 9 %), observable MT, identity loss after occlusion | `failure_modes.md` | 36l |
| `tracking/human_ceiling/` | human vs. human (V1b vs. V1) and model vs. human on V1 0–10 s, by how hidden a bee is, start/end types (decision 103) | `human_reference.md` | 36, 36o |
| `tracking/pipeline_facts/` | how P1 works on V1 (which detections enter which round, stitching links), a spot check of the links from the train yes/no answers, detector strip vs. board (descriptive, val + train) | `summary.md` | 58 |
| `test/c3_after_test/` | decision 115: V1, T1, T3 scored with the current stay typing (τ 12 s as seen first, τ 4.5 s = current); after the first test, not blind; `<clip>__C3_trackend_is_end_tau4.5.json` = the same pieces with every track end counted as leaving (grey mark of station 7) | `<clip>__C3_tau4.5.json` | 36 `--final-test` |
| `share/…__tau4.5_final_C3/` | **current** share per 5-min window and whole recording, 2123 + 2125 (decision 115) | `summary.md` | 50 `--final-test --variant C3 --tau 4.5` |
| `survival/…_fr1_40_fp40/` | **current** τ fit (4.37 s → 4.5 s) on non-test 2123 with the current stay typing | `summary.md` | 40 `--stays-tag …_fr1_40_fp40` |
| `tracking/human_ceiling/human_reference_C3.*` | human vs. model with the current stays (τ 4.5 s for the 0–30 s row) | `human_reference_C3.md` | 36o `--suffix _C3` |
| `tracking/censoring_audit/` | after the test: why 81 % of the 2125 arrivals are censored (track breaks, uncalibrated slit band), six typing candidates on V1 (none passes), slit-consistent shares on the whole recordings, hand-only crowding thirds (decision 114) | `summary.md` | 60 |
| `tracking/end_types/` | how stays end: end types per recording and pipeline vs. hand on V1, T1, T3, e.g. why 2125 is more censored (after the test, descriptive) | `summary.md` | 57 `--final-test` |
| `tracking/event_counts/` | does the pipeline work as an arrival/departure counter: single events vs. hand on V1, second hand pass for context (descriptive, val; it does not) | `summary.md` | 59 |
| `tracking/diagnosis/` | why bees get lost (hidden under other bees) | `diagnosis.md` | 36d |
| `tracking/journey.json` | every tracking attempt in order (input of the journey visual) | | by hand, 36j |
| `tracking/render_v1/` | debug renderer videos (local) | | 34 |
| `survival/<P1 tag>/` | τ fit on the non-test 2123 video: two-process model, τ = 11.9 s [10.1, 14.2] → 12 s, sensitivity | `summary.md` | 40 |
| `survival/…P1__final/` | frozen τ applied to the whole recordings 2123 and 2125 (no refit) | `summary.md` | 40 `--final-test` |
| `survival/check_V1/` | Level 3 on the val clip at τ 12 s | | 36 |
| `share/…__tau12/` | share of lingering arrivals per 5-min window, non-test 2123 | `summary.md` | 50 |
| `share/…__tau12_final/` | the same on the whole recordings 2123 + 2125 (**final**) | `summary.md` | 50 `--final-test` |
| `share/render/` | renderer v2 demo clip and still (local) | | 51 |
| `share/counts_estimator/` | share without tracking from the count autocorrelation (not adopted) and Peterson bounds of the tracked share (decisions 108–110) | `summary.md` | 55 |
| `share/movement_paths/` | how bees move during a stay (hand-clicked paths, 2123): path length, straightness, speed, time still, passing vs. lingering | `movement_paths.md` | 56 |
| `share/board_paths_final/` | where on the board stays spend their time: median depth per class, slit band, start/end types (figure local); `…_lost_ended/` = 'lost' counted as flown off | `summary.md` | 53 `--final-test` |
| `test/` | **one-time test:** Level 3 per clip and variant (T1 = 2123, T3 = 2125, V1 side by side), `freeze/freeze_manifest.json`, `test_access.log` (FREEZE / RUN / ACCESS lines) | `summary.md` | 36g, 36k |
| `slides/` | every slide visual (local PNGs, design system) | | 36b, 36j, 36k, 39, 40, 50, 52, 53 |
| `archive/` | dropped or superseded, kept for lineage (see below) | | |

## archive/
| folder | what | verdict |
|---|---|---|
| `archive/tracking/grid_V1/` | 9 tracker settings × 3 censoring rules (36b) | superseded by the search (`tracking/search_V1/`) |
| `archive/tracking/cotracker/` | CoTracker3, two variants, 21 settings | tie or worse than P1 |
| `archive/tracking/flight/` | speed rule for flying bees | no gain; the 0.25 s minimum stay does the job |
| `archive/tracking/identity/` | learned bee identity in the stitching (36e) | tie with P1 |
| `archive/tracking/linking/` | learned link model (36f) | tie with P1 |
| `archive/detector/v1.1/` | scores on the old label version v1.1 | superseded by labels v1.2 |
| `archive/dataset/labels_v1.1/` | conversion reports of labels v1.1 | superseded by labels v1.2 |
| `archive/dataset/tooltest/`, `_work/` | labelling-tool test, Phase-2 scratch (local, can't be regenerated) | kept |

## Old paths (before 26.11.2026, decision 100)
Older decisions and logs may name the phase folders. Old → new:
`phase0/` → `dataset/overview/` · `phase2/split|roi/` → `dataset/split|roi/` · rest of `phase2/` → `dataset/exploration/` · `phase3/` → `dataset/labels/` · `models/` → `detector/` · `phase4/comparison|speed/` → `detector/…` · `phase4/sam/` → `detector/sam_box_to_mask/` · `phase4/level3/search_V1|diagnosis|journey.json` and `phase4/final_race/` → `tracking/` · `phase4/level3/grid_V1|flight|cotracker`, `phase4/identity|linking/` → `archive/tracking/` · `phase4/render/` → `tracking/render_v1/` · `phase4/test/`, `freeze/`, `test_access.log` → `test/` · `phase5/survival/` → `survival/` · `phase5/level3_V1/` → `survival/check_V1/` · `phase6/share/` → `share/` · `phase6/render/` → `share/render/` · `phase4|5|6/visuals/` → `slides/` · `models/*/eval/archive_v1.1/` → `archive/detector/v1.1/`.

The test ran at commit `2c62c3d` with the old paths; `test/freeze/freeze_manifest.json` and `test/test_access.log` keep them as written then.
