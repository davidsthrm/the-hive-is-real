# Box -> mask quality of sam2.1_b.pt on val

Written by `scripts/37_sam.py --mode boxes`. Prompt = the box of each hand-labelled bee (crowd regions and unsure bees left out); reference = its hand mask (labels v1.2). Higher IoU = the SAM mask is closer to how we label a bee.

| subgroup | bees | IoU median | p10 | p90 | IoU >= 0.5 | IoU >= 0.75 |
|---|---|---|---|---|---|---|
| 2123 all | 740 | 0.879 | 0.776 | 0.931 | 99.9% | 92.6% |
| even | 391 | 0.878 | 0.772 | 0.931 | 100.0% | 92.6% |
| sunny | 349 | 0.879 | 0.780 | 0.931 | 99.7% | 92.6% |

CPU time per frame (all boxes of a frame in one call): median 1.3 s (cpu).
