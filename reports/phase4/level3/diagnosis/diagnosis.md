# Tracking diagnosis on V1 (val, 0-30 s)

Radius 15 px, click lag 15 frames. Script: scripts/36d_track_diagnosis.py.

- Hand-click lag: best shift 15 frames; moving clicks 10.4 px -> 6.0 px from the nearest detection (median).
- Detection ceiling: 84% of 167 stays detected in >= 80 % of frames.

| run | any track >= 80 % | one track >= 80 % | oracle stitching | deaths: older neighbour takes the bee |
|---|---|---|---|---|
| y26s_l12_n40_s0__bytetrack_b1s | 84% | 25% | 50% | 72% |
| y26s_l12_n40_s0__tracktrack_b1s | 78% | 26% | 50% | 44% |
| y26s_l12_n40_s0__bytetrack_b1s__P1 | 78% | 31% | 50% | 47% |
| y26s_l12_n40_s0__centroid_b1s__P2 | 91% | 26% | 37% | 68% |
| y26s_l12_n40_s0__centroid_b1s__mask | 91% | 25% | 31% | 67% |
