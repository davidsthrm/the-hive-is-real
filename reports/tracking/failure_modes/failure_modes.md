# Where P1 fails: every frame of every hand-clicked V1 stay (val, 0-30 s)

Script `scripts/36l_failure_modes.py`; 167 bees, 161814 bee-frames, 372 predicted stays (> 0.25 s); radius 20 px, occlusion = no detection + another clicked bee within 40 px; detections conf >= 0.25; click lag 15. Intervals: bootstrap over bees (B 2000, optimistic). OMT is a project-specific metric, not a benchmark standard; occlusion is a proxy from the other bees' clicks.

## Three numbers side by side

| metric | value [95 %] | bees |
|---|---|---|
| MT, scorer (time coverage of the matched prediction >= 80 %) | 0.44 [0.37, 0.51] | 167 |
| MT, frames (the matched prediction on the bee in >= 80 % of frames) | 0.34 [0.27, 0.41] | 167 |
| **Observable MT, visible** (occlusion frames left out) | **0.41 [0.34, 0.49]** | 167 |
| Observable MT, detected (frames with a detection only: tracking logic alone) | 0.41 [0.34, 0.49] | 167 |
| occlusion rate (share of bee-frames) | 0.09 [0.08, 0.11] | median per bee 0.08 |
| not detected (share of bee-frames, any reason) | 0.10 [0.08, 0.12] | |

## Every bee-frame by what happened (shares sum to 1)

| label | share [95 %] |
|---|---|
| tracked | 0.54 [0.48, 0.60] |
| ID switch | 0.27 [0.21, 0.33] |
| drift | 0.01 [0.00, 0.01] |
| fragmentation | 0.09 [0.06, 0.12] |
| piece dropped | 0.00 [0.00, 0.00] |
| detected, not tracked | 0.02 [0.02, 0.03] |
| occlusion | 0.06 [0.05, 0.08] |
| detection miss | 0.00 [0.00, 0.00] |

## Bees not mostly tracked (frames): main failure label

| label | bees |
|---|---|
| ID switch | 64 |
| fragmentation | 26 |
| occlusion | 15 |
| drift | 4 |
| detected, not tracked | 2 |

## Mostly tracked by how hidden a bee is (share of its frames occluded)

| occluded | bees | MT frames | MT scorer [95 %] |
|---|---|---|---|
| 0%-5% | 58 | 0.55 | 0.62 [0.48, 0.74] |
| 5%-25% | 91 | 0.26 | 0.38 [0.29, 0.48] |
| 25%-100% | 18 | 0.00 | 0.17 [0.00, 0.33] |

## When is the identity lost?

A correctly tracked bee loses its prediction (tracked -> ID switch or fragmentation) 211 times. In the second before, the bee was occluded in **87%** [81%, 92%] of these losses, against 15% [13%, 18%] of 1418 moments of correct tracking (every 60th tracked frame). Occlusion does not cost much while it lasts (it is a few % of the frames); it costs afterwards, when the identity comes back on the wrong bee and stays there. That is why leaving the occluded frames out (observable MT) barely raises MT.
