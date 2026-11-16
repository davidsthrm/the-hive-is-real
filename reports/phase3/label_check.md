# Label check – rounds 1

Written by `scripts/21_check_labels.py`. Review sheets (local only): `reports/phase3/label_check/review_overlaps_1.png`.

## Overlaps above 20% of the smaller bee (7)

Shape numbers count from 1 in JSON order. Fill in the last column: ok (two real bees) / fixed / merged into crowd.

| # | split | frame | shapes | position | overlap | kind | your verdict |
|---|---|---|---|---|---|---|---|
| 1 | val | `rec2123_seq026_f0300` | 58 + 59 | x 754, y 172 | 57% | overlap | |
| 2 | train | `rec2123_seq058_f0300` | 41 + 60 | x 716, y 192 | 21% | overlap | |
| 3 | val | `rec2123_seq063_f0300` | 60 + 61 | x 615, y 144 | 36% | overlap | |
| 4 | val | `rec2123_seq063_f0300` | 80 + 81 | x 723, y 224 | 26% | overlap | |
| 5 | val | `rec2123_seq065_f0300` | 69 + 70 | x 566, y 276 | 26% | overlap | |
| 6 | test | `rec2123_seq070_f0100` | 42 + 49 | x 642, y 170 | 44% | overlap | |
| 7 | test | `rec2123_seq071_f0900` | 56 + 57 | x 826, y 262 | 24% | overlap | |

## Bees shorter than 1/3 of a bee (policy rule 3): 0

## Bees per frame

| split | frames | bees min / median / max | crowd regions per frame (median) |
|---|---|---|---|
| train | 10 | 59 / 64 / 88 | 5 |
| val | 12 | 52 / 62 / 76 | 6 |
| test | 40 | 16 / 48 / 83 | 4 |
