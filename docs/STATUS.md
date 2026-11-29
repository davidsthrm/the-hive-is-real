# STATUS – as of 29.11.2026

Where the project stands and what is left, nothing else. Numbers with intervals and explanations: [results/README.md](results/README.md). Why things were decided: [decisions.md](decisions.md). Open: [open-questions.md](open-questions.md). Day logs, reviews and fixes up to 25.11.: [archive/STATUS_log_2026-11-23_to_25.md](archive/STATUS_log_2026-11-23_to_25.md), [archive/STATUS_log_2026-11-16_to_22.md](archive/STATUS_log_2026-11-16_to_22.md).

**In one line:** the pipeline is frozen and the one-time test is done (25.11., decision 98); what is left is the slides, the rehearsal and the merge. Presentation 01.12.2026, three German slides.

## Phases
| phase | content | status | where the result is |
|---|---|---|---|
| 0–1 | setup, scoping, lingering research (D1–D6) | ✅ 05.11. | [research_lingering.md](research/research_lingering.md) |
| 2 | data exploration, ROI v1, annotation policy, split v1 | ✅ | `config/roi.json`, `splits/split_v1.json`, [annotation_policy_v1.2.md](method/annotation_policy_v1.2.md) |
| 3 | labels (92 frames, 5,851 bees) + detector v1 `y26s_l12_n40_s0` | ✅ 16.11. | [models.md](method/models.md), `reports/detector/` |
| 4 | tracking (P1 = ByteTrack + tight stitching), stay ground truth, freeze, one-time test | ✅ 25.11. | [tracking.md](method/tracking.md), [test_results.md](results/test_results.md), `reports/tracking/`, `reports/test/` |
| 5 | survival analysis, τ = 12 s | ✅ 23.11., applied to whole recordings 25.11. | [survival.md](method/survival.md), `reports/survival/` |
| 6 | share per 5-min window, renderer v2; demo clip for the slide-2 hexagon (2125, 140–160 s, decision 99) | ✅ 25./26.11. | `reports/share/`, clip `reports/share/render/demo_hex_2125.mp4` + synced counter card `demo_hex_2125_counter.mp4` (first frame: verweilt 15 = bees already violet; end of clip: passiert 11, verweilt 35; local); **where on the board** (decision 102): lingering time median depth 0.49 (2123) / 0.34 (2125), `reports/share/board_paths_final/`, slide visual `reports/slides/board_paths.png` |
| 7–9 | discussion, slides, Q&A, rehearsal | 🔄 | [presentation/](presentation/presentation_brief.md), `design/` |

## Headline results (details and sources: [results/README.md](results/README.md))
- **Finding bees:** detector AP50 0.983 (2123 test) vs. 0.974 (2125 test), gap +0.009 [−0.006, +0.023]; the non-learning baseline drops from 0.687 to 0.303.
- **Following bees:** 44 % of the hand-clicked val bees are followed through ≥ 80 % of their stay (goal was 75 %); the limit is bees hidden under other bees. Nothing beat P1 in the final race (decision 93).
- **τ = 12 s** [10.1, 14.2] from the two-process fit on the non-test 2123 video.
- **Lingering verdict per stay (F1):** 0.72 val, 0.58 test 2123, 0.65 test 2125.
- **Human reference (V1b, decision 111):** on the same 10 s, human vs. human mostly tracked 0.86, verdict F1 (> 5 s) 0.95; P1 vs. human 0.52 / 0.75. Rarely hidden bees: P1 0.75 (human 0.92); often hidden: 0.26 (human 0.65); over 30 s rarely hidden bees 0.62, verdict F1 0.91. Failure modes on V1: ID switch 27 % of bee-frames, 87 % of identity losses follow an occlusion ([tracking_failures.md](results/tracking_failures.md)).
- **Share of lingering arrivals:** whole 2123 0.43 [0.41, 0.45] (0.37–0.49 per 5-min window, no trend); whole 2125 0.72 [0.65, 0.78], but 81 % of its arrivals end censored (0.47 if lost means left). On a 60-s test clip the share was off by −0.24 (2123) and +0.14 (2125), so window shares carry that error on top of their interval.

**26.11.:** German study guide for the talk and the Q&A in [lernsuite/](lernsuite/README.md) (story, methods, metrics, attempts, literature, 42 answers, slide feedback, flash cards); as a click-through app in the design system: `docs/lernsuite/app/index.html` (`scripts/06_lernsuite_app.py`). **27.11.:** extended so nothing is only in the English docs: 20 deep-dive expandables (formulas, losses, architectures, paper details), section E on the ten post-test literature methods, 38 paper fact sheets, 22 critical follow-up questions (43–64), and an app appendix with all 142 Markdown files of the repo (foldable sections, full-text search, suite links open the document). New descriptive numbers (nothing in the frozen pipeline changed): naive Level-3 baseline on V1 (share −0.56 with track end = stay end, +0.02 censored; `reports/tracking/naive_baseline/`), constant-guess comparison ([results/README.md §3.3](results/README.md)), 2123 vs. 2125, crowding vs. accuracy, hand-label effort (873 bees, 253 bee-minutes, ~8.8 h) and split leak (`scripts/54_project_facts.py`, `reports/dataset/facts/facts.md`).

**26.11., night (decisions 103–107):** after the test, five literature- and diagnosis-based attempts on val/train with rules fixed beforehand (contact cuts, identity-aware relinking, appearance in the assignment, two slit end rules; 32 settings): **none beats P1**, so P1 and every reported number stay. New finding for the Discussion: the share depends more on start/end typing at the slit (0.33–0.97 on the same V1 tracks) than on tracking. No fresh test clips (David: at most one hour of labelling, decision 106); his hour goes to V1b. Table: `reports/tracking/attempts_v2/summary.md`.

**27.11., night 2 (decisions 108–110):** deep literature search (five threads, report `docs/research/deep_research/reports/`) and ten more settings from five methods (anTraX, BiVOSIA, identity-checked hidden-bee links, a count-only queueing estimator, Peterson bounds): **none beats P1**; P1 and every reported number stay. Peterson band for the share added (2123: 0.16–0.97 around 0.42).

**27.11. (decision 111):** V1b scored (`36o_human_reference.py`, type table outside the frozen scorer); movement paths from hand clicks, descriptive (`56_movement_paths.py`); slide visuals `station7_test.png` (F1 with the trivial-guess mark, share as arrows hand → measured) and `human_vs_model.png` (under the Kaplan–Meier panel); F1 chance mark corrected (2p/(1+p), not the prevalence); study guide: talk in bullet points with the story (07 part 1), 84 Q&A answers, audit findings resolved. **28.11.:** speaker text (07 §3–6) matched to the final slide screenshots; 11 answers on slide elements (85–95, with a table slide element → question); slides final (decision 112; visible vs. said-only table in 07 §9.1).

**29.11.:** how a stay ends is now explained everywhere in the study guide (all typing rules, why 2125 is censored far more: the slit rule fires on 18 % of arrivals vs. 43 % in 2123), three new answers (96–98), slide notes and speech for stations 5, 6 and 8 updated (roughly 30 s more spoken text, estimated), the unequal "295 vs. 56" corrected in the guide; new descriptive script `scripts/57_end_types.py` → `reports/tracking/end_types/` (after the test, nothing changed in the pipeline). Study guide on tracking extended (02 §B1–B6 step by step, answers 99–104, flash cards) and three wrong statements fixed (slit rule excludes only *ends* from stitching; boxes come from the detector, not from the mask; round 1 needs IoU × confidence ≥ 0.3); new `scripts/58_tracker_facts.py` → `reports/tracking/pipeline_facts/` (val + train): 5.3 % of assignments from round 2, 894 links on V1, and a spot check of the links from the train yes/no answers: 25 of 45 decidable pairs the same bee (56 % [41, 69], mostly uncertainty-sampled). New numbers cheat sheet `lernsuite/09_zahlen.md` (own page in the app); „window intervals overlap“ corrected in test_results and qa_prep §12 (one pair does not). Two descriptions corrected in the study guide and method docs (nothing retrained or re-scored): in the detector trainings mosaic was never switched off for the last 10 epochs (every fine-tuning run stopped early before epoch 290; the setting in decision 54 stays as logged); and „the pipeline uses only the mask centroid“ now reads: of each mask the stay rules use only the centroid, the tracker uses box and confidence.

## What is left
| when | David | Claude |
|---|---|---|
| Fri 27.11. | slides: station-7 graphic and `human_vs_model.png` under Kaplan–Meier, F1 mark „alle verweilen“ ([lernsuite 07 archive, part C](archive/lernsuite_07_archiv_2026-11-29.md)) | done: V1b, failure modes, paths, study guide |
| Sun 29.11. | renderer demo (morning, not critical) | on request |
| Sat 28.–Mon 30.11. | rehearsal (15 min), Q&A drill | Q&A drill on request |
| after the rehearsals | PR `phase5/results` → `main` (`phase4/tracking` merged as #5) | git commands |
| Tue 01.12. | presentation | |
