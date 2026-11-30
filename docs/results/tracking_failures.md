# Where the tracker fails – failure modes of P1 on V1 (26.11.2026)

Diagnosis after the one-time test, on the hand-clicked **val** clip V1 only (2123 seq 063, 0–30 s, 167 bees, 161,814 bee-frames); the test answers T1/T3 are not used. Nothing here changes the frozen pipeline (decision 98). Script `scripts/36l_failure_modes.py`; numbers `reports/tracking/failure_modes/failure_modes.{md,json}` (sensitivity: `failure_modes_r15_o40.*`, `failure_modes_r30_o40.*`); figures `reports/tracking/failure_modes/failure_modes.png` (report), `reports/slides/tracking_failures.png` (slide). Intervals: bootstrap over bees, 2,000 resamples (optimistic: bees of one crowd share errors).

## 1. Question
"Mostly tracked" (MT) on V1 is 0.44: is that because bees are hidden (occlusion), or because the tracking logic loses them (ID switches, fragmentation, drift)? Proposed by a colleague: break the 44 % into error categories, and add an **observable MT** (OMT) that only counts the frames in which a bee can actually be seen.

## 2. How each frame is labelled
Every frame of every hand-clicked stay gets exactly one label (first that applies). The bee's own prediction p* is the scorer's match (`36_eval_stays.py`: gate 40 px, tIoU ≥ 0.1, predicted stays > 0.25 s). A detection, track or prediction belongs to the **nearest** clicked bee within 20 px (half a bee): in a crowd a neighbour sits closer than one bee length, and its own detection or track must not count for this bee.

| label | rule | colleague's category |
|---|---|---|
| tracked | p* is active and belongs to the bee | – |
| ID switch | p* belongs to another clicked bee; or the prediction on this bee belongs, for ≥ 0.25 s elsewhere, to another bee | ID switch |
| drift | p* is active but belongs to no clicked bee | tracking drift |
| fragmentation | another prediction (never on another bee) is on the bee: a piece that was not stitched | fragmentation |
| piece dropped | a track is on the bee but in no predicted stay (≤ 0.25 s or off the board) | fragmentation |
| detected, not tracked | a detection belongs to the bee, but no track | (tracker start thresholds) |
| occlusion | no detection belongs to the bee and another clicked bee is within 40 px (one bee) | occlusion |
| detection miss | no detection belongs to the bee and no clicked bee is within 40 px | detection failure |

"Occluded" is a proxy from the other bees' clicks (every bee on the board in 0–30 s is clicked), never from a model: no detection plus a neighbour within one bee length = hidden under it or merged into its detection. **OMT is a project-specific metric defined here, not a benchmark standard.**

## 3. Results

| metric | value [95 %] | n |
|---|---|---|
| MT, scorer (matched prediction covers ≥ 80 % of the stay in time) | **0.44** [0.37, 0.51] | 167 bees |
| MT, frames (the matched prediction is on the bee in ≥ 80 % of frames) | 0.34 [0.27, 0.41] | 167 |
| **Observable MT, visible** (occluded frames left out) | **0.41** [0.34, 0.49] | 167 |
| Observable MT, detected (only frames with a detection: tracking logic alone) | 0.41 [0.34, 0.49] | 167 |
| occlusion rate (share of bee-frames) | **0.09** [0.08, 0.11] | median per bee 0.08 |

| every bee-frame by label | share [95 %] |
|---|---|
| tracked | 0.54 [0.48, 0.60] |
| ID switch | **0.27** [0.21, 0.33] |
| fragmentation | 0.09 [0.06, 0.12] |
| occlusion | 0.06 [0.05, 0.08] |
| detected, not tracked | 0.02 [0.02, 0.03] |
| drift | 0.01 [0.00, 0.01] |
| piece dropped, detection miss | < 0.01 each |

Bees not mostly tracked (frames), by their main failure: ID switch 64, fragmentation 26, occlusion 15, drift 4, detected-not-tracked 2.

**Mostly tracked by how often a bee is occluded** (MT scorer):

| occluded in … of its frames | bees | MT [95 %] |
|---|---|---|
| < 5 % | 58 | **0.62** [0.48, 0.74] |
| 5–25 % | 91 | 0.38 [0.29, 0.48] |
| ≥ 25 % | 18 | 0.17 [0.00, 0.33] |

**When the identity is lost:** a correctly tracked bee loses its prediction (tracked → ID switch or fragmentation) 211 times. In the second before, the bee was occluded in **87 %** [81, 92] of these losses, against **15 %** [13, 18] of 1,418 moments of correct tracking.

Sensitivity (radius 15 / 30 px): OMT 0.40 / 0.41, ID-switch share 0.26 / 0.29, occlusion rate 0.12 / 0.09; the picture is the same.

## 4. What it means
1. **The colleague's hypothesis, tested:** if occlusion only cost the occluded frames, OMT would be much higher than MT. It is not (0.41 vs. 0.44 scorer, 0.34 frames). Hidden frames are only 9 % of the time.
2. **But occlusion is still the cause:** bees that are rarely hidden are tracked in 62 % of cases, often-hidden bees in 17 %, and 87 % of all identity losses happen within a second of an occlusion (base rate 15 %). **Occlusion does not cost while it lasts; it costs afterwards.** The likely mechanism (consistent with the numbers, not observed bee by bee): when two bees overlap, the detector sees one blob; when they separate, the tracker gives the identity back to the wrong bee and keeps it. That is the 27 % "ID switch" share, the largest error.
3. **The detector is not the problem in the open:** a free-standing bee is practically never missed (detection miss < 1 % of frames); "detected but not tracked" is 2 %.
4. **What would help, in this order:** (a) keep both bees apart while they overlap, i.e. crowd instance labels for the detector (the missing data, S.83–84), so there is no blob to hand over; (b) a re-identification right after an occlusion: tried as the learned identity network and the link model, both tied with P1 (decision 93), because unmarked bees look alike at ~40 px; (c) a better camera angle or resolution. Point trackers (Lucas–Kanade, CoTracker3) do not keep an identity through a full overlap either; CoTracker3 was tried and tied or lost (decision 93).

### 4b. Why not cut the crowded part of the board out of the ROI?
Where the 211 identity losses happen: **86 % in the right, denser half** (which holds 67 % of the bee-frames), so about 3× the loss rate per frame of the left half; along the board they are spread (slit band 19 % of losses on 13 % of frames, front edge 23 % on 20 %, open board 58 % on 67 %). But the right half also holds **65 % of the lingering bees** (68 of 104 hand stays > 12 s). A crowd-free ROI would therefore (1) drop most of the population the share is about (lingering happens in crowds), (2) cut stays at an inner border, turning lingering bees into passers-by if the cut counts as an end (as the cut variants did: mostly tracked 0.46–0.49, share −0.29 to −0.58, `reports/tracking/search_V1/cuts.csv`) or into heavily censored stays if it counts as censoring (the 2125 problem, §4 of [test_results.md](test_results.md)), and (3) be chosen on V1 after the test. Already in P1: a track that ends inside a crowd is cut there and censored (crowd rule). Descriptive alternative without changing the pipeline: the planned board-position analysis (share by board region on the whole recordings).

**Q&A (German):** „Die Trauben auszuschneiden hilft dem Tracking, aber nicht der Frage: Zwei Drittel der verweilenden Bienen sitzen genau dort. Wir würden die Fehler los, aber auch die Bienen, um die es geht.“

## 5. Limits
One val clip, 30 s, one annotator; the hand path is interpolated between clicks every 10 frames and corrected for the click lag (median 6 px from the detection), so a 20-px radius is the smallest that is fair. "Occluded" is a proxy (a neighbour within one bee and no detection), not a visibility label. The ID-switch label also catches swaps the scorer forgives (it checks space only at a stay's ends), which is why MT by frames (0.34) is below the scorer's MT (0.44). Val only: these numbers inform the Discussion, they are not test results.

## 6. For the slides and the Q&A
- **Discussion line (German):** „Verdeckung kostet nicht, solange sie dauert, sondern danach: 87 % der Identitätsverluste folgen auf eine Verdeckung. Selten verdeckte Bienen verfolgen wir zu 62 %, oft verdeckte zu 17 %.“
- **Slide visual:** `reports/slides/tracking_failures.png` (MT by how often a bee is occluded, with intervals and n) — evidence for the title „Verdeckte Bienen begrenzen das Tracking“.
- **Q&A „Ist die Logik oder die Verdeckung schuld?“:** „Die Verdeckung – aber indirekt. Lasse ich die verdeckten Frames weg, steigt der Anteil kaum (41 statt 44 %). Der Fehler entsteht beim Auseinandergehen: Dann bekommt die falsche Biene die Identität.“
