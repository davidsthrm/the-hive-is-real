# Box -> mask quality of data/models/sam3/sam3.pt on val

Written by `scripts/37_sam.py --mode boxes`. Prompt = the box of each hand-labelled bee (crowd regions and unsure bees left out); reference = its hand mask (labels v1.2). Higher IoU = the SAM mask is closer to how we label a bee.

| subgroup | bees | IoU median | p10 | p90 | IoU >= 0.5 | IoU >= 0.75 |
|---|---|---|---|---|---|---|
| 2123 all | 740 | 0.828 | 0.719 | 0.893 | 100.0% | 82.7% |
| even | 391 | 0.830 | 0.719 | 0.895 | 100.0% | 83.4% |
| sunny | 349 | 0.824 | 0.719 | 0.892 | 100.0% | 81.9% |

CPU time per frame (all boxes of a frame in one call): median 0.7 s (mps).
