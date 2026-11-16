# Re-export of the labelling images – data/images_v2 vs. data/labelling

Written by `scripts/16_export_labelling_images.py --out data/images_v2` on 10.11.2026 (OpenCV 5.0.0, FFmpeg backend). Numbers only. Decision 53.

- Images written: 92; each decoded twice (seek / from the start) with identical result; PNG read back identically.
- Compared with the first export next to the labels: 92 images.
- Mean absolute difference per image: median 1.30, max 1.56 grey levels; largest single-pixel difference 12; identical images: 0.
- Mean signed shift new − old over all images: blue +1.07, green +0.44, red -1.84.

| split | recording | images | mean abs. difference, median (max) | max pixel difference |
|---|---|---|---|---|
| train | 2123 | 40 | 1.42 (1.56) | 11 |
| val | 2123 | 12 | 1.41 (1.52) | 9 |
| test | 2123 | 20 | 1.30 (1.55) | 12 |
| test | 2125 | 20 | 1.23 (1.27) | 8 |
