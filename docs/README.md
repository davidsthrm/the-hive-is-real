# docs – what is where

Source of truth for the project (the vault only holds summaries). Sorted by purpose; filenames never change, so `git log --follow` keeps each file's history.

## Living documents (updated at the end of every step)
| file | for |
|---|---|
| [STATUS.md](STATUS.md) | where the project stands, schedule, next steps |
| [decisions.md](decisions.md) | every decision, numbered and dated, with the reason |
| [open-questions.md](open-questions.md) | what is still open (incl. metric priorities and targets) |

## research/ – background and literature
| file | for |
|---|---|
| [research_lingering.md](research/research_lingering.md) | what "lingering" means, literature, operational definition, D1–D6 |
| [research_training.md](research/research_training.md) | training setup research (Ultralytics version, settings, trackers) |

## method/ – how we measure and label (versioned protocols are frozen)
| file | for |
|---|---|
| [evaluation_plan.md](method/evaluation_plan.md) | §0 terms (bootstrap, COCO matching, mostly tracked, HOTA/IDF1, bee-size scaling); Levels 1–3, metrics, ground truth, human ceiling |
| [models.md](method/models.md) | §0 how the technologies work (CNN, YOLO-seg architecture, YOLO26/11/v8, YOLOE, SAM 2.1/3, baseline); every detector tried: kind, config, Kaggle sessions and GPU time, results, why |
| [tracking.md](method/tracking.md) | §0 how tracking works (SORT core, ByteTrack, the six other trackers, stitching, censoring); every tracker and stitching method tried, the diagnosis, the product pipeline P1, limits |
| [results/README.md](results/README.md) | results tracker: every headline number for the slides with interval, n, source and a plain explanation (why we did it, how it works, what it won); final race; one-time test summary (§6) |
| [results/test_results.md](results/test_results.md) | one-time test (25.11., decision 98): every Level 1 and Level 3 number with interval, n and source file; the sheet the slides are filled from |
| [survival.md](method/survival.md) | how the survival analysis works and why: censoring, Kaplan–Meier, two-process fit, τ criterion, LR/bootstrap/BIC, cluster bootstrap, share S(τ), known weak points (24.11.) |
| [annotation_policy_v1.2.md](method/annotation_policy_v1.2.md) | how bees are labelled (current, frozen; older versions in `archive/`) |
| [labelling_howto.md](method/labelling_howto.md) | X-AnyLabeling setup and workflow |
| [stay_protocol_v1.md](method/stay_protocol_v1.md) | how the stay ground truth is clicked (frozen 17.11.) |

## presentation/ – slides (German)
| file | for |
|---|---|
| [design.md](presentation/design.md) | design rules for figures and slide visuals: analysis style vs. slide style "Die Türsteher" (`src/tuersteher/style.py`), colours and their meaning, chart rules | (superseded for visuals by the repo design system: [../design/README.md](../design/README.md), decision 97)
| [design_system.md](design_system.md) | how-to for the design system in code: `tuersteher.style`, chart helpers, `scripts/04_check_style.py`; rules in [design/README.md](../design/README.md) (decisions 94–97) |
| [presentation_brief.md](presentation_brief.md) | hand-off to the slide chat: frame, story, number ledger with slots (decision 94) |
| [slides_v0.md](presentation/slides_v0.md) | draft of the three slides: text, one figure per point, speaker timing, Q&A prep (23.11.; numbers filled after the test) |
| [demo_notes.md](presentation/demo_notes.md) | working notes for the demo and presentation days (git commands to run, 24.11.) |
| [qa_prep.md](presentation/qa_prep.md) | longer Q&A answers to David's questions (split buffer, split unit, masks vs. boxes, naive share, tracker vs. linking, crowds, test expectation), German |

## reference/ – rules and setup
| file | for |
|---|---|
| [lecture_rules.md](reference/lecture_rules.md) | binding rules from Prof. Schutera's slides (loaded by `CLAUDE.md`) |
| [setup.md](reference/setup.md) | environment, Hugging Face, Kaggle sessions and upload lineage |

## archive/ – superseded versions (kept for lineage, never edited)
Annotation policies v1 and v1.1; [STATUS log 16.–22.11.](archive/STATUS_log_2026-11-16_to_22.md) (superseded schedule and day logs); [open questions closed 24.11.](archive/open_questions_closed_2026-11-24.md) (verbatim, with what closed each).
