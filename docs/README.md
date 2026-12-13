# docs – what to read

**docs/ vs. reports/:** `docs/` is written by hand: what we did, why, and what the numbers mean. `reports/` is written by the scripts: the raw scores, tables and figures, never edited by hand. A number in `docs/` always names the `reports/` file it comes from. Source of truth for the project. Code and its outputs have their own maps: [scripts/README.md](../scripts/README.md), [reports/README.md](../reports/README.md).

## To understand the project, read in this order
1. [../README.md](../README.md): the question, the pipeline and the result in one page; [story.md](story.md): how the project unfolded, dead ends and lessons.
2. [STATUS.md](STATUS.md): where it stands now and what is left.
3. [results/README.md](results/README.md): every headline number with interval, n, source and a plain explanation, step by step (detector → tracking → τ → share → test). [results/test_results.md](results/test_results.md) holds every number of the one-time test.
4. The method behind each step. Each file first explains how it works in plain words (§0 in models, tracking and evaluation plan), then lists every attempt and why it was kept or dropped:

| step | file |
|---|---|
| what "lingering" means, literature, the rules D1–D6 | [research/research_lingering.md](research/research_lingering.md) |
| how we score (Levels 1–3, bootstrap, mostly tracked, ground truth) | [method/evaluation_plan.md](method/evaluation_plan.md) |
| seeing bees: every detector tried | [method/models.md](method/models.md) |
| following bees: every tracker and stitching attempt, why P1 | [method/tracking.md](method/tracking.md) |
| from stays to τ and the share: censoring, Kaplan–Meier, two-process fit | [method/survival.md](method/survival.md) |

5. Why something was decided: [decisions.md](decisions.md) (numbered, dated, append-only). What is still open: [open-questions.md](open-questions.md).

## Protocols (frozen; a change is a new version)
| file | for |
|---|---|
| [method/annotation_policy_v1.2.md](method/annotation_policy_v1.2.md) | how bees are labelled (older versions in `archive/`) |
| [method/stay_protocol_v1.md](method/stay_protocol_v1.md) | how the stay ground truth is clicked |
| [method/labelling_howto.md](method/labelling_howto.md) | X-AnyLabeling setup and workflow |

## Slides, explanation in German and design
| file | for |
|---|---|
| [slides/die_tuersteher_folien.pdf](slides/die_tuersteher_folien.pdf) | the three German slides as presented on 01.12.2026, video frames replaced by placeholders (`scripts/61_public_slides.py`) |
| [lernsuite/README.md](lernsuite/README.md) | **German explanation of the project**: `00_flugloch.md` (when a stay starts and ends, why so much is censored), `01_methode.md` (the method step by step), `02_zahlen.md` (every result number with interval and n), `05_literatur.md` (literature and paper fact sheets), `08_vertiefung.md` (every detail) |
| [../design/README.md](../design/README.md) | design system "Die Türsteher" (rules, components); code how-to: [../design/using_in_code.md](../design/using_in_code.md) |

## Reference
| file | for |
|---|---|
| [dev.md](dev.md) | dev notes: repository layout, short setup, pipeline scripts, how the README images are made |
| [reference/setup.md](reference/setup.md) | environment, Hugging Face, Kaggle sessions and upload lineage |
| [research/research_training.md](research/research_training.md) | training setup research (Ultralytics version, settings) |

## archive/ – superseded, kept verbatim for lineage
Annotation policies v1 and v1.1 · STATUS day logs [16.–22.11.](archive/STATUS_log_2026-11-16_to_22.md) and [23.–25.11.](archive/STATUS_log_2026-11-23_to_25.md) (incl. the reviews, fixes and the run-up to the test) · [open questions closed 24.11.](archive/open_questions_closed_2026-11-24.md) · [figure design rules of 25.11.](archive/design_rules_2026-11-25.md) (superseded by `design/`).
