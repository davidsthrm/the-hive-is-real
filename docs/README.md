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
| [evaluation_plan.md](method/evaluation_plan.md) | Levels 1–3, metrics, ground truth, human ceiling |
| [models.md](method/models.md) | every detector tried: kind, config, Kaggle sessions and GPU time, results, why |
| [annotation_policy_v1.2.md](method/annotation_policy_v1.2.md) | how bees are labelled (current, frozen; older versions in `archive/`) |
| [labelling_howto.md](method/labelling_howto.md) | X-AnyLabeling setup and workflow |
| [stay_protocol_v1.md](method/stay_protocol_v1.md) | how the stay ground truth is clicked (frozen 17.11.) |

## reference/ – rules and setup
| file | for |
|---|---|
| [lecture_rules.md](reference/lecture_rules.md) | binding rules from Prof. Schutera's slides (loaded by `CLAUDE.md`) |
| [setup.md](reference/setup.md) | environment, Hugging Face, Kaggle sessions and upload lineage |

## archive/ – superseded versions (kept for lineage, never edited)
Annotation policies v1 and v1.1.
