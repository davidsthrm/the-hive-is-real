# scripts/ – which script does what

Numbered by phase (0x setup, 1x data, 2x labels + detector, 3x tracking + test, 4x survival, 5x share + demo). Every script explains itself: `.venv/bin/python scripts/<name>.py --help` (run command, inputs, outputs, reasoning) and never runs on `--help`. Outputs go to `reports/` ([map](../reports/README.md)); data, tracks and predictions to `data/` (local only).

## The product chain (what produces the reported numbers)
| step | script | does |
|---|---|---|
| detect | `31_detect_video.py` | detector v1 on every frame of whole sequences → detection cache |
| track | `32_track.py` | ByteTrack over the cache (P1 settings) → tracks |
| stays | `33_stays.py` | tracks → stays on the board (ROI, tight stitching, censoring) |
| score | `22_eval_masks.py` (frames, Level 1), `36_eval_stays.py` (stays, Level 3) | against the hand labels / hand clicks, with bootstrap intervals |
| τ | `40_survival.py` | Kaplan–Meier, two-process fit, τ; `--final-test`: frozen τ on whole recordings |
| share | `50_share.py` | share of lingering arrivals per 5-min window |
| board | `53_board_paths.py` | where on the board stays spend their time: dwell-weighted paths of passing vs. lingering stays, median depth, map of all detections (`--final-test`) |
| test | `36g_final_test.py` | freeze + the one-time test (ran 25.11.; refuses a second run) |
| demo | `51_render_v2.py` | the video with each bee's dwell time, passing vs. lingering colours; `--hex` = crop for the slide-2 demo hexagon (`--fill`, `--shape mask|box`); `--counter` = a second, frame-synced video: card 'passiert / verweilt' (stays since clip start; a piece that starts as a fragment is drawn but not counted again) |

Shared code: `src/tuersteher/` (`scoring.py`, `tracking.py`, `survival.py`, `testgate.py`, `style.py`, …). `_bootstrap.py` makes it importable.

## By phase
| phase | scripts |
|---|---|
| 0 setup | `00_check_env` (is the machine ready) · `01_inspect_dataset` (dataset overview) · `02_download_sequences` · `03_extract_frames` (frames + contact sheets) · `04_check_style` (visuals use the design system) · `05_design_css` (design tokens → CSS) · `06_lernsuite_app` (German study guide `docs/lernsuite/*.md` → click-through app `docs/lernsuite/app/index.html` in the design system, plus an appendix with every other Markdown file of the repo, foldable and searchable) |
| 1 data (Phase 2) | `10_board_crops` · `11_roi_proposals` · `12_policy_examples` (annotation policy close-ups) · `13_crowding` · `14_lingering_windows` · `15_make_split` (split v1) · `16_export_labelling_images` |
| 2 labels + detector (Phase 3) | `20_convert_labels` (→ COCO / YOLO) · `21_check_labels` · `22_eval_masks` (Level-1 scorer) · `23_baseline` (no-learning baseline) · `24_predict` · `25_figures` · `26_label_version` (v1.2) · `27_train_subsets` (learning curve) |
| 3 tracking + test (Phase 4) | `30_stay_clicker` (+ `.html`: hand-click the stay ground truth) · `31`–`33` (chain above) · `34_render` (debug renderer v1) · `36i_final_race` (`--stay-args`, `--share-key`, `--with-raw`: rerun with the current typing, 30.11.) · `36_eval_stays` (Level-3 scorer) · `36d_track_diagnosis` · `36l_failure_modes` (every bee-frame labelled: ID switch, fragmentation, occlusion; observable MT) · `36o_human_reference` (V1b vs. V1 and P1 vs. V1 by how often a bee is hidden, start/end types; `--visuals`) · `36i_final_race` (the tracker decision) · `36g_final_test` · `36j_tracking_visuals`, `36k_test_visuals` (slides) |
| 3 tracking – tried and dropped | `36m_det_embeddings` (identity vector per cached detection) · `36n_attempts_v2` (after-test attempts A1–A3 under the rule of decision 103) · `36b_tracker_grid` (first grid) · `36c_tracker_search` (search that found P1) · `36e_bee_identity` · `36f_link_model` · `36h_link_questions` (active-learning app) — outputs in `reports/archive/tracking/` or `reports/tracking/search_V1/` |
| 3 detector side track | `35_compare_detectors` · `37_sam` · `38_external_data` · `39_detector_story` (speed + selection path) |
| 4 survival (Phase 5) | `40_survival` |
| 5 share + demo (Phase 6) | `50_share` · `51_render_v2` · `52_slide_collage` (intro slide) · `53_board_paths` · `60_censoring_audit` (censoring decomposition, slit/break typing candidates, decision 114; current pipeline since decision 115: `33_stays.py` + `--frag-gap-s 1 --frag-dist 40 --hive-px 60 --front-px 40`, τ 4.5 s; `50_share.py --variant C3 --tau 4.5`, `36k_test_visuals.py --variant C3_tau4.5 --src reports/test/c3_after_test --suffix _C3`, `36o_human_reference.py --pred <C3 stays> --tau 4.5 --suffix _C3`) · `56_movement_paths` (descriptive: path length, straightness, speed, time still, from hand-clicked paths; `--visuals`) · `55_share_from_counts` (share from the count autocorrelation without tracking + Peterson bounds; decision 108) · `54_project_facts` (descriptive facts for the Q&A: 2123 vs. 2125, crowding vs. accuracy, hand-label effort, split leak; `--final-test`) · `57_end_types` (end types per recording, pipeline vs. hand on V1/T1/T3; descriptive; `--final-test`) · `58_tracker_facts` (which detections enter which ByteTrack round, stitching links, spot check of the links from the train yes/no answers, detector strip vs. board; descriptive, val + train) · `59_event_counts` (stay starts and ends as single arrival/departure events, pipeline vs. hand on V1; descriptive, val) |

Kaggle GPU training runs from `notebooks/` (`train_yolo26seg.ipynb` = detector v1).
