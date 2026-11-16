# Pre-labels round 2

Written by `scripts/24_predict.py --prelabel 2`. Model `y26s_grey_n10_s0` (best.pt sha256 `b4304e9d4f2d`), images `data/images_v2`, labels into `data/labelling/round2`. Decision 56: conf >= 0.8 -> `bee`, 0.5-0.8 -> `bee_check`, below dropped.
Totals: 30 frames, 1563 `bee`, 1086 `bee_check` (36.2 per frame to confirm or delete), 312 dropped between 0.25 and 0.5.
Round trip = IoU between the written polygon (filled) and the model mask; checks that the JSON says what the model said.

| frame | light | bee | bee_check | dropped (0.25-0.5) | bees in several parts | round trip IoU median | min |
|---|---|---|---|---|---|---|---|
| rec2123_seq016_f0900.png | sunny | 46 | 35 | 8 | 0 | 0.990 | 0.975 |
| rec2123_seq018_f0300.png | sunny | 44 | 43 | 12 | 0 | 0.989 | 0.951 |
| rec2123_seq019_f1500.png | sunny | 49 | 30 | 8 | 0 | 0.991 | 0.979 |
| rec2123_seq021_f0300.png | sunny | 48 | 37 | 7 | 0 | 0.991 | 0.966 |
| rec2123_seq023_f0300.png | sunny | 53 | 31 | 6 | 0 | 0.990 | 0.975 |
| rec2123_seq024_f0300.png | sunny | 43 | 39 | 11 | 0 | 0.989 | 0.974 |
| rec2123_seq037_f0300.png | even | 37 | 57 | 14 | 0 | 0.989 | 0.976 |
| rec2123_seq039_f0300.png | even | 54 | 36 | 13 | 0 | 0.989 | 0.959 |
| rec2123_seq040_f0300.png | even | 48 | 40 | 14 | 0 | 0.990 | 0.957 |
| rec2123_seq043_f0300.png | even | 52 | 41 | 15 | 0 | 0.990 | 0.968 |
| rec2123_seq044_f0300.png | even | 50 | 43 | 9 | 0 | 0.990 | 0.977 |
| rec2123_seq045_f0300.png | even | 50 | 31 | 11 | 0 | 0.990 | 0.957 |
| rec2123_seq048_f0300.png | even | 59 | 26 | 11 | 0 | 0.990 | 0.972 |
| rec2123_seq051_f1500.png | even | 51 | 35 | 4 | 1 | 0.990 | 0.973 |
| rec2123_seq054_f0300.png | even | 43 | 39 | 9 | 0 | 0.989 | 0.839 |
| rec2123_seq055_f1500.png | even | 60 | 31 | 8 | 0 | 0.989 | 0.978 |
| rec2123_seq056_f0300.png | even | 57 | 37 | 12 | 0 | 0.989 | 0.919 |
| rec2123_seq059_f0300.png | even | 56 | 42 | 11 | 0 | 0.988 | 0.945 |
| rec2123_seq060_f0300.png | even | 61 | 31 | 13 | 0 | 0.989 | 0.895 |
| rec2123_seq073_f0900.png | even | 55 | 38 | 9 | 0 | 0.989 | 0.942 |
| rec2123_seq075_f0900.png | even | 53 | 46 | 13 | 0 | 0.989 | 0.922 |
| rec2123_seq077_f0300.png | even | 50 | 31 | 5 | 0 | 0.988 | 0.970 |
| rec2123_seq078_f0900.png | even | 54 | 35 | 10 | 0 | 0.990 | 0.959 |
| rec2123_seq081_f0900.png | even | 59 | 29 | 14 | 0 | 0.988 | 0.957 |
| rec2123_seq082_f0300.png | even | 53 | 35 | 8 | 0 | 0.989 | 0.971 |
| rec2123_seq084_f0300.png | even | 60 | 30 | 9 | 0 | 0.989 | 0.960 |
| rec2123_seq085_f0300.png | even | 55 | 39 | 7 | 0 | 0.989 | 0.974 |
| rec2123_seq086_f0300.png | even | 56 | 35 | 14 | 0 | 0.990 | 0.977 |
| rec2123_seq088_f0300.png | even | 61 | 30 | 7 | 0 | 0.989 | 0.968 |
| rec2123_seq089_f0900.png | even | 46 | 34 | 20 | 0 | 0.990 | 0.973 |
