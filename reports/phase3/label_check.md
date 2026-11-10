# Label check – rounds 1

Written by `scripts/21_check_labels.py`. Review sheets (local only): `reports/phase3/label_check/review_overlaps_1.png`, `reports/phase3/label_check/review_overlaps_2.png`.

## Overlaps above 20% of the smaller bee (18)

Shape numbers count from 1 in JSON order. Fill in the last column: ok (two real bees) / fixed / merged into crowd.

| # | split | frame | shapes | position | overlap | kind | your verdict |
|---|---|---|---|---|---|---|---|
| 1 | train | `rec2123_seq015_f0300` | 18 + 19 | x 568, y 258 | 21% | overlap | |
| 2 | val | `rec2123_seq026_f0300` | 58 + 59 | x 754, y 172 | 57% | overlap | |
| 3 | val | `rec2123_seq026_f1500` | 59 + 60 | x 844, y 189 | 24% | overlap | |
| 4 | val | `rec2123_seq027_f0300` | 22 + 23 | x 442, y 179 | 20% | overlap | |
| 5 | val | `rec2123_seq028_f1500` | 38 + 39 | x 653, y 293 | 24% | overlap | |
| 6 | test | `rec2123_seq033_f0900` | 14 + 15 | x 461, y 273 | 28% | overlap | |
| 7 | train | `rec2123_seq058_f0300` | 41 + 60 | x 716, y 192 | 21% | overlap | |
| 8 | val | `rec2123_seq063_f0300` | 48 + 51 | x 723, y 222 | 32% | overlap | |
| 9 | val | `rec2123_seq063_f0300` | 62 + 63 | x 615, y 144 | 36% | overlap | |
| 10 | val | `rec2123_seq065_f0300` | 34 + 35 | x 566, y 276 | 26% | overlap | |
| 11 | test | `rec2123_seq068_f0100` | 49 + 50 | x 798, y 247 | 20% | overlap | |
| 12 | test | `rec2123_seq069_f1700` | 30 + 31 | x 535, y 219 | 24% | overlap | |
| 13 | test | `rec2123_seq070_f0100` | 12 + 13 | x 366, y 154 | 20% | overlap | |
| 14 | test | `rec2123_seq070_f0100` | 44 + 53 | x 642, y 170 | 44% | overlap | |
| 15 | test | `rec2123_seq070_f0100` | 49 + 50 | x 708, y 254 | 35% | overlap | |
| 16 | test | `rec2123_seq071_f0900` | 56 + 57 | x 826, y 262 | 24% | overlap | |
| 17 | train | `rec2123_seq074_f0300` | 53 + 54 | x 703, y 180 | 30% | overlap | |
| 18 | test | `rec2125_seq007_f0900` | 25 + 27 | x 197, y 180 | 24% | overlap | |

## Bees shorter than 1/3 of a bee (policy rule 3): 0

## Bees per frame

| split | frames | bees min / median / max | crowd regions per frame (median) |
|---|---|---|---|
| train | 10 | 59 / 64 / 88 | 5 |
| val | 12 | 52 / 62 / 76 | 6 |
| test | 40 | 16 / 48 / 83 | 4 |
