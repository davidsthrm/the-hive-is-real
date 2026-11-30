# Where P1 fails: every frame of every hand-clicked V1 stay (val, 0-30 s)

Script `scripts/36l_failure_modes.py`; 167 bees, 161814 bee-frames, 372 predicted stays (> 0.25 s); radius 30 px, occlusion = no detection + another clicked bee within 40 px; detections conf >= 0.25; click lag 15. Intervals: bootstrap over bees (B 200, optimistic). OMT is a project-specific metric, not a benchmark standard; occlusion is a proxy from the other bees' clicks.

## Three numbers side by side

| metric | value [95 %] | bees |
|---|---|---|
| MT, scorer (time coverage of the matched prediction >= 80 %) | 0.44 [0.37, 0.52] | 167 |
| MT, frames (the matched prediction on the bee in >= 80 % of frames) | 0.35 [0.29, 0.44] | 167 |
| **Observable MT, visible** (occlusion frames left out) | **0.41 [0.34, 0.49]** | 167 |
| Observable MT, detected (frames with a detection only: tracking logic alone) | 0.41 [0.34, 0.49] | 167 |
| occlusion rate (share of bee-frames) | 0.09 [0.07, 0.11] | median per bee 0.07 |
| not detected (share of bee-frames, any reason) | 0.09 [0.07, 0.11] | |

## Every bee-frame by what happened (shares sum to 1)

| label | share [95 %] |
|---|---|
| tracked | 0.54 [0.49, 0.61] |
| ID switch | 0.29 [0.23, 0.35] |
| drift | 0.00 [0.00, 0.00] |
| fragmentation | 0.08 [0.05, 0.10] |
| piece dropped | 0.00 [0.00, 0.00] |
| detected, not tracked | 0.02 [0.02, 0.03] |
| occlusion | 0.06 [0.05, 0.08] |
| detection miss | 0.00 [0.00, 0.00] |

## Bees not mostly tracked (frames): main failure label

| label | bees |
|---|---|
| ID switch | 72 |
| fragmentation | 20 |
| occlusion | 14 |
| detected, not tracked | 2 |

## Mostly tracked by how hidden a bee is (share of its frames occluded)

| occluded | bees | MT frames | MT scorer |
|---|---|---|---|
| 0%-5% | 68 | 0.53 | 0.59 |
| 5%-25% | 84 | 0.27 | 0.38 |
| 25%-100% | 15 | 0.00 | 0.13 |
