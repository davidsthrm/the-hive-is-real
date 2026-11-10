# Label conversion report – v1.1_round1

Settings: rounds [1], policy v1.1, opening kernel 5 px (ellipse), crowd in YOLO = grey, split v1.
Written by `scripts/20_convert_labels.py`. Numbers only; no images or labels.

## Counts per split

| split | images | bees | unsure (ignored in scoring) | flying | crowd regions | greyed px in YOLO copy |
|---|---|---|---|---|---|---|
| train | 10 | 685 | 3 | 4 | 47 | 147017 |
| val | 12 | 753 | 14 | 4 | 71 | 212590 |
| test | 40 | 1946 | 26 | 11 | 155 | – |

Unlabelled images skipped: 0
Multi-part bees (same group_id): 0

## Overlaps (policy rule 6)

- Overlapping bee pairs: 632, of which 486 share < 5 % of the smaller mask; 15243 px reassigned to the closer bee centre.
- Pairs above 20% of the smaller mask, for review in X-AnyLabeling (18):

  - `rec2123_seq015_f0300` shapes [17] + [18] (0-based order in the JSON), around x=568, y=258: 122 px = 21%
  - `rec2123_seq026_f0300` shapes [57] + [58] (0-based order in the JSON), around x=754, y=172: 360 px = 57%
  - `rec2123_seq026_f1500` shapes [58] + [59] (0-based order in the JSON), around x=844, y=189: 131 px = 24%
  - `rec2123_seq027_f0300` shapes [21] + [22] (0-based order in the JSON), around x=442, y=179: 135 px = 20%
  - `rec2123_seq028_f1500` shapes [37] + [38] (0-based order in the JSON), around x=653, y=293: 132 px = 24%
  - `rec2123_seq033_f0900` shapes [13] + [14] (0-based order in the JSON), around x=461, y=273: 153 px = 28%
  - `rec2123_seq058_f0300` shapes [40] + [59] (0-based order in the JSON), around x=716, y=192: 97 px = 21%
  - `rec2123_seq063_f0300` shapes [47] + [50] (0-based order in the JSON), around x=723, y=222: 190 px = 32%
  - `rec2123_seq063_f0300` shapes [61] + [62] (0-based order in the JSON), around x=615, y=144: 151 px = 36%
  - `rec2123_seq065_f0300` shapes [33] + [34] (0-based order in the JSON), around x=566, y=276: 170 px = 26%
  - `rec2123_seq068_f0100` shapes [48] + [49] (0-based order in the JSON), around x=798, y=247: 135 px = 20%
  - `rec2123_seq069_f1700` shapes [29] + [30] (0-based order in the JSON), around x=535, y=219: 164 px = 24%
  - `rec2123_seq070_f0100` shapes [11] + [12] (0-based order in the JSON), around x=366, y=154: 101 px = 20%
  - `rec2123_seq070_f0100` shapes [43] + [52] (0-based order in the JSON), around x=642, y=170: 197 px = 44%
  - `rec2123_seq070_f0100` shapes [48] + [49] (0-based order in the JSON), around x=708, y=254: 173 px = 35%
  - `rec2123_seq071_f0900` shapes [55] + [56] (0-based order in the JSON), around x=826, y=262: 136 px = 24%
  - `rec2123_seq074_f0300` shapes [52] + [53] (0-based order in the JSON), around x=703, y=180: 149 px = 30%
  - `rec2125_seq007_f0900` shapes [24] + [26] (0-based order in the JSON), around x=197, y=180: 398 px = 24%

## Opening (decision 40)

- Pixels changed per bee mask: median 0.8 %, p95 2.5 %, max 8.3 % (n = 3384).
- Masks split into more parts by the opening: 6. Masks the opening would have deleted (kept unopened): 0.

## Self-check

- YOLO polygon re-drawn at full resolution vs. mask, IoU: min 1.000, mean 1.0000 (n = 1438).
- Test images are not copied to the YOLO folder (decision 34).
