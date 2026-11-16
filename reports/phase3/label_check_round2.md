# Label check – rounds 2 (labels `data/labelling_v1.2`)

Written by `scripts/21_check_labels.py`. Review sheets (local only): `reports/phase3/label_check_round2/review_overlaps_1.png`, `reports/phase3/label_check_round2/review_overlaps_2.png`, `reports/phase3/label_check_round2/review_small_1.png`.

## Overlaps above 20% of the smaller bee (14)

Shape numbers count from 1 in JSON order. Fill in the last column: ok (two real bees) / fixed / merged into crowd.

| # | split | frame | shapes | position | overlap | kind | your verdict |
|---|---|---|---|---|---|---|---|
| 1 | train | `rec2123_seq018_f0300` | 18 + 24 | x 327, y 178 | 64% | overlap | |
| 2 | train | `rec2123_seq018_f0300` | 77 + 78 | x 348, y 202 | 25% | overlap | |
| 3 | train | `rec2123_seq023_f0300` | 72 + 83 | x 641, y 289 | 24% | overlap | |
| 4 | train | `rec2123_seq023_f0300` | 80 + 81 | x 893, y 135 | 26% | overlap | |
| 5 | train | `rec2123_seq039_f0300` | 89 + 90 | x 552, y 145 | 40% | overlap | |
| 6 | train | `rec2123_seq045_f0300` | 12 + 71 | x 806, y 267 | 33% | overlap | |
| 7 | train | `rec2123_seq048_f0300` | 86 + 87 | x 395, y 246 | 37% | overlap | |
| 8 | train | `rec2123_seq055_f1500` | 74 + 75 | x 812, y 166 | 33% | overlap | |
| 9 | train | `rec2123_seq059_f0300` | 79 + 80 | x 322, y 198 | 42% | overlap | |
| 10 | train | `rec2123_seq075_f0900` | 20 + 47 | x 445, y 249 | 23% | overlap | |
| 11 | train | `rec2123_seq075_f0900` | 87 + 88 | x 690, y 298 | 39% | overlap | |
| 12 | train | `rec2123_seq084_f0300` | 87 + 88 | x 758, y 142 | 27% | overlap | |
| 13 | train | `rec2123_seq086_f0300` | 14 + 78 | x 897, y 292 | 48% | overlap | |
| 14 | train | `rec2123_seq086_f0300` | 38 + 79 | x 807, y 287 | 22% | overlap | |

## Bees shorter than 1/3 of a bee (policy rule 3): 1

## Bees per frame

| split | frames | bees min / median / max | crowd regions per frame (median) |
|---|---|---|---|
| train | 30 | 69 / 83 / 92 | 4 |
