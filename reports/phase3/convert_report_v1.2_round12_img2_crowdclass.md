# Label conversion report – v1.2_round12_img2_crowdclass

Settings: rounds [1, 2], policy v1.2 (labels `data/labelling_v1.2`), opening kernel 5 px (ellipse), crowd in YOLO = class, split v1, images from `data/images_v2`.
Written by `scripts/20_convert_labels.py`. Numbers only; no images or labels.

## Counts per split

| split | images | bees | unsure (ignored in scoring) | flying | crowd regions | greyed px in YOLO copy |
|---|---|---|---|---|---|---|
| train | 40 | 3154 | 17 | 18 | 182 | 0 |
| val | 12 | 752 | 12 | 4 | 71 | 0 |
| test | 40 | 1945 | 26 | 10 | 155 | – |

Unlabelled images skipped: 0
Multi-part bees (same group_id): 0

## Overlaps (policy rule 6)

- Overlapping bee pairs: 1145, of which 908 share < 5 % of the smaller mask; 21115 px reassigned to the closer bee centre.
- Pairs above 20% of the smaller mask, for review in X-AnyLabeling (11):

  - `rec2123_seq026_f0300` shapes [57] + [58] (0-based order in the JSON), around x=754, y=172: 360 px = 57%
  - `rec2123_seq058_f0300` shapes [40] + [59] (0-based order in the JSON), around x=716, y=192: 97 px = 21%
  - `rec2123_seq063_f0300` shapes [59] + [60] (0-based order in the JSON), around x=615, y=144: 151 px = 36%
  - `rec2123_seq063_f0300` shapes [79] + [80] (0-based order in the JSON), around x=723, y=224: 127 px = 26%
  - `rec2123_seq065_f0300` shapes [68] + [69] (0-based order in the JSON), around x=566, y=276: 129 px = 26%
  - `rec2123_seq070_f0100` shapes [41] + [48] (0-based order in the JSON), around x=642, y=170: 197 px = 44%
  - `rec2123_seq071_f0900` shapes [55] + [56] (0-based order in the JSON), around x=826, y=262: 136 px = 24%
  - `rec2123_seq039_f0300` shapes [88] + [89] (0-based order in the JSON), around x=551, y=146: 105 px = 26%
  - `rec2123_seq055_f1500` shapes [73] + [74] (0-based order in the JSON), around x=814, y=168: 152 px = 20%
  - `rec2123_seq075_f0900` shapes [92] + [93] (0-based order in the JSON), around x=693, y=297: 90 px = 21%
  - `rec2123_seq086_f0300` shapes [37] + [78] (0-based order in the JSON), around x=807, y=287: 71 px = 22%

## Opening (decision 40)

- Pixels changed per bee mask: median 0.7 %, p95 2.3 %, max 8.3 % (n = 5851).
- Masks split into more parts by the opening: 6. Masks the opening would have deleted (kept unopened): 0.

## Self-check

- YOLO polygon re-drawn at full resolution vs. mask, IoU: min 1.000, mean 1.0000 (n = 4159).
- Test images are not copied to the YOLO folder (decision 34).
