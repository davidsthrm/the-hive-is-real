# Label check – rounds 2 (labels `data/labelling_v1.2`)

Written by `scripts/21_check_labels.py`. Review sheets (local only): `reports/phase3/label_check_round2_after/review_overlaps_1.png`, `reports/phase3/label_check_round2_after/review_small_1.png`.

## Overlaps above 20% of the smaller bee (4)

Shape numbers count from 1 in JSON order. Fill in the last column: ok (two real bees) / fixed / merged into crowd.

| # | split | frame | shapes | position | overlap | kind | your verdict |
|---|---|---|---|---|---|---|---|
| 1 | train | `rec2123_seq039_f0300` | 89 + 90 | x 551, y 146 | 26% | overlap | |
| 2 | train | `rec2123_seq055_f1500` | 74 + 75 | x 814, y 168 | 20% | overlap | |
| 3 | train | `rec2123_seq075_f0900` | 93 + 94 | x 693, y 297 | 21% | overlap | |
| 4 | train | `rec2123_seq086_f0300` | 38 + 79 | x 807, y 287 | 22% | overlap | |

## Bees shorter than 1/3 of a bee (policy rule 3): 1

## Bees per frame

| split | frames | bees min / median / max | crowd regions per frame (median) |
|---|---|---|---|
| train | 30 | 69 / 83 / 92 | 4 |
