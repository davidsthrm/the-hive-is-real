# docs – what to read

**docs/ vs. reports/:** `docs/` is written by hand: what we did, why, and what the numbers mean. `reports/` is written by the scripts: the raw scores, tables and figures, never edited by hand. A number in `docs/` always names the `reports/` file it comes from. Source of truth for the project (the vault only holds summaries). Code and its outputs have their own maps: [scripts/README.md](../scripts/README.md), [reports/README.md](../reports/README.md).

## To understand the project, read in this order
1. [../README.md](../README.md): the question, the pipeline and the result in one page.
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

## Presentation (01.12.2026, three German slides)
| file | for |
|---|---|
| [presentation/presentation_brief.md](presentation/presentation_brief.md) | hand-off to the slide chat: frame, story per slide, number ledger |
| [presentation/slides_v0.md](presentation/slides_v0.md) | German slide text, one figure per point, speaking plan |
| [presentation/qa_prep.md](presentation/qa_prep.md) | longer German answers for the Q&A |
| [lernsuite/README.md](lernsuite/README.md) | **German study guide** for the talk and the Q&A (26.11.): the whole story step by step, every method and architecture, metrics, everything tried, literature map with 38 paper fact sheets, deep-dive expandables (formulas, architectures), answers to 126 questions (incl. 22 critical follow-ups and, 29.11., how tracking works and why this detector, tracker and each tested option), a numbers cheat sheet (`09_zahlen.md`), the ten hardest examiner questions with follow-ups (`10_kreuzverhoer.md`, 30.11.), slide feedback, flash cards; click-through app in the design system: `lernsuite/app/index.html` (built by `scripts/06_lernsuite_app.py`), with an appendix holding every Markdown file of the repo, foldable and full-text searchable |
| [../design/README.md](../design/README.md) | design system "Die Türsteher" (rules, components); code how-to: [../design/using_in_code.md](../design/using_in_code.md) |

## Reference
| file | for |
|---|---|
| [reference/lecture_rules.md](reference/lecture_rules.md) | binding rules from Prof. Schutera's slides (loaded by `CLAUDE.md`) |
| [reference/setup.md](reference/setup.md) | environment, Hugging Face, Kaggle sessions and upload lineage |
| [research/research_training.md](research/research_training.md) | training setup research (Ultralytics version, settings) |

## archive/ – superseded, kept verbatim for lineage
Annotation policies v1 and v1.1 · STATUS day logs [16.–22.11.](archive/STATUS_log_2026-11-16_to_22.md) and [23.–25.11.](archive/STATUS_log_2026-11-23_to_25.md) (incl. the reviews, fixes and the run-up to the test) · [open questions closed 24.11.](archive/open_questions_closed_2026-11-24.md) · [figure design rules of 25.11.](archive/design_rules_2026-11-25.md) (superseded by `design/`) · [demo notes 24.11.](archive/demo_notes_2026-11-24.md) (git commands of 24.11., done) · [study guide 07, parts archived 29.11.](archive/lernsuite_07_archiv_2026-11-29.md) (spoken text, long background notes, project story, slide brief; chapter 07 now keeps only notes and links).
