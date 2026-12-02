# STATUS – as of 01.12.2026: project complete

Where the project stands, nothing else. Numbers with intervals and explanations: [results/README.md](results/README.md). Why things were decided: [decisions.md](decisions.md). What stayed open: [open-questions.md](open-questions.md). Day logs up to 25.11.: [archive/](README.md#archive--superseded-kept-verbatim-for-lineage).

**In one line:** detector and tracker frozen and tested once (25.11., decision 98); stay typing rebuilt and τ refitted on 30.11. (decisions 114–115), test clips rescored after the first test and labelled so; presented on 01.12.2026 (DHBW, Prof. Schutera, three German slides). The repository was then prepared for public release (decision 116).

## Phases
| phase | content | status | where the result is |
|---|---|---|---|
| 0–1 | setup, scoping, lingering research (D1–D6) | ✅ 05.11. | [research_lingering.md](research/research_lingering.md) |
| 2 | data exploration, ROI v1, annotation policy, split v1 | ✅ | `config/roi.json`, `splits/split_v1.json`, [annotation_policy_v1.2.md](method/annotation_policy_v1.2.md) |
| 3 | labels (92 frames, 5,851 bees) + detector v1 `y26s_l12_n40_s0` | ✅ 16.11. | [models.md](method/models.md), `reports/detector/` |
| 4 | tracking (P1 = ByteTrack + tight stitching), stay ground truth, freeze, one-time test | ✅ 25.11. | [tracking.md](method/tracking.md), [test_results.md](results/test_results.md), `reports/tracking/`, `reports/test/` |
| 5 | survival analysis, τ = 4.5 s (refitted 30.11., decision 115) | ✅ 23.11. / 30.11. | [survival.md](method/survival.md), `reports/survival/` |
| 6 | share per 5-min window, renderer v2; demo clip for the slide-2 hexagon (2125, 140–160 s, decision 99) | ✅ 25./26.11., 30.11. | `reports/share/`, clip `reports/share/render/demo_hex_2125_neu.mp4` + counter card (local, dataset pixels); **where on the board** (decision 102): lingering time median depth 0.49 (2123) / 0.34 (2125), `reports/share/board_paths_final/`, slide visual `reports/slides/board_paths.png` |
| 7–9 | discussion, slides, presentation | ✅ 01.12. | [results/README.md](results/README.md), German explanation [lernsuite/](lernsuite/README.md), `design/` |

## Headline results (final, decision 115; details [results/README.md](results/README.md))
- **Finding bees:** detector AP50 0.983 (2123 test) vs. 0.974 (2125 test), gap +0.009 [−0.006, +0.023]; the non-learning baseline drops from 0.687 to 0.303.
- **Following bees:** 40 / 33 / 37 % of the hand-clicked bees (val / test 2123 / test 2125) mostly tracked by one track; median 4–5 pieces per stay; the limit is bees hidden under other bees. Nothing beat P1 in the final race (decision 93).
- **Start and end:** an end is observed only in the slit band (1.5 bee lengths), the front-edge band (1 bee length) or at the board line; a break with a new piece within 1 s and 1 bee length is censored and no arrival.
- **τ = 4.5 s** (fit 4.37 [2.73, 6.94]; passing 1.6 s, lingering 72 s) from the two-process fit on the non-test 2123 video; sensitivity 0.8–20.3 s.
- **Lingering verdict per stay (F1):** 0.69 val, 0.66 test 2123, 0.76 test 2125 (chance 0.48 / 0.45 / 0.40).
- **Human reference (V1b, decision 111):** on the same 10 s, human vs. human mostly tracked 0.86; P1 vs. human 0.54. Rarely / sometimes / often hidden: P1 0.79 / 0.33 / 0.26, human 0.92 / 0.88 / 0.65.
- **Share of lingering arrivals:** whole 2123 0.77 [0.75, 0.79] (n 3,591, 73 % censored; 0.74–0.83 per 5-min window, no trend); whole 2125 0.81 [0.75, 0.86] (n 538, 83 % censored). On the hand-clicked clips the share is off by −0.09 (val), −0.14 (test 2123) and +0.03 (test 2125); test clips rescored after the first test.

## What would come next
- **Fewer censored stays:** track bees through crowds (crowd instance labels, slit entry/exit labels; marked bees or RFID as ground truth). Censoring (73 % / 83 %) is the main limitation, not the detector.
- **Tracker after the new typing:** P1 has the smallest share error on val; CoTracker3 as motion model is narrowly better on F1 ([open-questions.md](open-questions.md)).
- **Generalisation:** one unseen setup (2125) only; more hives and days are needed before any robustness claim.
- **Board paths** (decision 102) were computed with the old typing; rerun with the typing of decision 115.
