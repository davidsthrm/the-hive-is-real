# Label conversion report – v1.2_round1_img2

Settings: rounds [1], policy v1.2 (labels `data/labelling_v1.2`), opening kernel 5 px (ellipse), crowd in YOLO = grey, split v1, images from `data/images_v2`.
Written by `scripts/20_convert_labels.py`. Numbers only; no images or labels.

## Counts per split

| split | images | bees | unsure (ignored in scoring) | flying | crowd regions | greyed px in YOLO copy |
|---|---|---|---|---|---|---|
| train | 10 | 685 | 3 | 4 | 47 | 147013 |
| val | 12 | 752 | 12 | 4 | 71 | 212654 |
| test | 40 | 1945 | 26 | 10 | 155 | – |

Unlabelled images skipped: 0
Multi-part bees (same group_id): 0

## Overlaps (policy rule 6)

- Overlapping bee pairs: 634, of which 493 share < 5 % of the smaller mask; 13769 px reassigned to the closer bee centre.
- Pairs above 20% of the smaller mask, for review in X-AnyLabeling (7):

  - `rec2123_seq026_f0300` shapes [57] + [58] (0-based order in the JSON), around x=754, y=172: 360 px = 57%
  - `rec2123_seq058_f0300` shapes [40] + [59] (0-based order in the JSON), around x=716, y=192: 97 px = 21%
  - `rec2123_seq063_f0300` shapes [59] + [60] (0-based order in the JSON), around x=615, y=144: 151 px = 36%
  - `rec2123_seq063_f0300` shapes [79] + [80] (0-based order in the JSON), around x=723, y=224: 127 px = 26%
  - `rec2123_seq065_f0300` shapes [68] + [69] (0-based order in the JSON), around x=566, y=276: 129 px = 26%
  - `rec2123_seq070_f0100` shapes [41] + [48] (0-based order in the JSON), around x=642, y=170: 197 px = 44%
  - `rec2123_seq071_f0900` shapes [55] + [56] (0-based order in the JSON), around x=826, y=262: 136 px = 24%

## Opening (decision 40)

- Pixels changed per bee mask: median 0.8 %, p95 2.5 %, max 8.3 % (n = 3382).
- Masks split into more parts by the opening: 6. Masks the opening would have deleted (kept unopened): 0.

## Self-check

- YOLO polygon re-drawn at full resolution vs. mask, IoU: min 1.000, mean 1.0000 (n = 1437).
- Test images are not copied to the YOLO folder (decision 34).
