# Tracking – every tracker and stitching method we tried, how and why (as of 23.11.2026)

One place for the tracking results: what turns detections into stays, how it is measured, every attempt with its number, why the chosen pipeline is P1, and what limits it. Counterpart of [models.md](models.md) (detectors). Decisions: 67 (frame rate, crowd rule), 78–79 (stay GT, metrics), 83 (P1, click lag, bee scale, censoring), 84 (train-track labels, freeze Thu 26.11.). Working log with dates: [STATUS](../STATUS.md). Numbers: **V1 val only** (2123, seq 063, 0–30 s, 167 hand-clicked stays, detector v1); the test clips T1/T3 are untouched until the one-time test.

## The product pipeline: P1
`32_track.py` ByteTrack (track_high 0.6, new_track 0.7, match 0.7, buffer 1 s, no GMC) → `33_stays.py` on-board runs (ROI v1, mask centroid), flicker 0.25 s, **global stitching** (gap 1 s, 20 px, no overlap, never across the slit), crowd rule k = 2 / d = 40 px, a bee lost in a crowd is **right-censored** (decision 83) → `36_eval_stays.py`.

| metric (V1, 95 % bootstrap interval over stays) | P1 |
|---|---|
| mostly tracked (one predicted stay covers >= 80 % of the clicked stay, tIoU >= 0.5) | **0.44** |
| lingering F1 at τ 10 s (provisional), positive = lingering | **0.76 [0.69, 0.82]**, precision 0.78 |
| share of lingering stays, Kaplan–Meier, predicted − true | **−0.02 [−0.08, 0.04]** (all stays); −0.14 on stays with an observed start |
| predicted stays for 167 clicked stays | 477 |
| click-lag correction (15 frames) on vs. off | no change (±0.01) |

**Bulk runs (23.11.):** P1 tracked the three contiguous non-test 2123 runs as whole timelines (seq 15–29, 35–66, 72–89; 23,213 stays) for the τ fit (`scripts/40_survival.py`). For these 16-min runs the global stitching in `33_stays.py` is solved per independent group of candidate pairs instead of one dense matrix (10⁸ pairs, ~10 GB); the stays are byte-identical on V1 for four settings. The freeze and one-time test run P1 through `scripts/36g_final_test.py` (dry run on V1 reproduces the table above).

## 1. How tracking is measured
Hand-clicked stays (stay protocol v1), not per-frame track GT (decision 76), so HOTA/IDF1 are not computable (decision 79). Per clicked stay: the best-matching predicted stay (spatial gate 40 px ≈ 1 bee, temporal IoU) → **mostly tracked** = covered >= 80 % (MOT16 convention, as in Bozek et al. 2018), plus lingering precision/recall/F1/AP, dwell-time error and the share of lingering stays (Kaplan–Meier with censoring). Since 22.11. a stay that runs past the scored window is cut at its real position (before: a straight line, which penalised long stays: +8 points for every tracker), and "not over-merged" (tIoU >= 0.5) keeps stitched stays of two bees from counting.

## 2. Diagnosis: why bees get lost (`scripts/36d_track_diagnosis.py`)
- The detector finds the bee (conf >= 0.25, 15 px) in >= 80 % of its frames for **84 %** of the stays; some track is on the bee for **78–91 %**, but **one** track for only **25–31 %**.
- At track deaths the neighbour takes over the bee's spot (44–72 %). The spot then holds a **normal-size** mask in 73 % of the cases and a merged double-size mask in only 15 %: mostly **one bee hides the other**, and the camera sees only the top one.
- Oracle: perfect stitching of today's track pieces would reach only **31–50 %**, because the pieces themselves already mix bees. This is the ceiling of any method that only re-joins pieces.
- 140 of 167 clicked bees move more than one bee length; hand clicks trail a moving bee by 0.25 s (absorbed by the 40 px gate).

## 3. Every attempt (in the order made; mostly tracked, not over-merged)
| # | attempt | result | verdict | source |
|---|---|---|---|---|
| 1 | ByteTrack, Ultralytics defaults (first scorer) | 0.26 | start | `reports/phase4/level3/grid_V1/` |
| 2 | fair scorer (stays cut at their real position) | 0.34 | kept | `search_V1/race/` |
| 3 | 152 settings of 7 trackers (ByteTrack, OC-SORT, Deep OC-SORT, BoT-SORT, TrackTrack, FastTrack, own) × thresholds, buffers; ~750 random combinations | 0.37 (ByteTrack, confidence 0.6) | kept | `search_V1/trackers.csv` |
| 4 | own tracker: mask centroids / mask overlap (`src/tuersteher/tracking.py`) | 0.34–0.37 | no gain | `search_V1/trackers.csv` |
| 5 | merge-aware mask tracker (keep templates while bees touch) | 0.35, F1 0.47 | dead end | STATUS |
| 6 | loose stitching (30–40 px, across the slit) | ≤ 0.34 | dead end: merges different bees | `search_V1/trackers.csv` |
| 7 | detector NMS 0.8 / 0.9 / NMS-free head | ≤ 0.41 | dead end: duplicates | [models.md](models.md) |
| 8 | **tight stitching** (1 s, 20 px, never across the slit) | **0.44**, share −0.02 | **P1** | `search_V1/ladder/` |
| 9 | own centroid tracker + tight stitching (P2) | 0.47, precision 0.59, share −0.24 | side path | `search_V1/ladder/` |
| 10 | cut tracks at jumps / at the slit, then stitch | 0.46–0.49, share −0.29 / −0.58 | side path | `search_V1/cuts.csv` |
| 11 | two trackers must agree (P1 × P2) | 0.42, precision 0.88 | dead end | STATUS |
| 12 | learned bee identity (triplet CNN on train-sequence tracks) / raw-pixel appearance in the stitching | 0.44 / 0.455 | no real gain | `reports/phase4/identity/` |
| 13 | hidden-bee witness (same neighbour at both ends, up to 8 s) | 0.31–0.41 | dead end | `search_V1/more/` |
| 14 | forward × backward tracking consensus | 0.38–0.43 | dead end | `search_V1/more/` |
| 15 | split merged masks (2-means) | 0.34–0.41 | dead end: false bees | `search_V1/more/` |
| – | start tracks only at confidence 0.8 | 0.25–0.32 | dead end: bees never restart | STATUS |

Robustness of P1: one-step changes of each parameter 0.32–0.44; board halves left 0.52 / right 0.37 (denser).

## 4. Limits and what's next
- With this detector the limit is **hidden bees**, not the tracker: the information is in the video for 78–91 % of the stays, but no rule recovers the identity once one bee covers another.
- Published hive trackers get further only with identity models trained on **validated** trajectories: Bozek et al. 2021, ~79 % of trajectories over 5 min (inside the hive, other metric); Bozek et al. 2018, 46 % mostly tracked over 5 min, 71–74 % over 2 min ([research_lingering.md](../research/research_lingering.md) §6).
- Our detector never saw separated bees in crowds (crowds greyed in the labels, decision 41/56).
- Next (decision 84, running): hand-clicked train tracks → identity and link model on clean labels, adopted only if > 0.04 better than P1 on V1. After that: crowd instance labels for a detector v2.
- Built 24.11. (decision 86): `scripts/36h_link_questions.py`, the yes/no question app for the active-learning loop below; its answers feed `36f --train` next to the clicked train windows.
- Optional, if David has time before the freeze (decision 85): **active-learning loop for the link model** on train sequences only. The link model proposes the links it is least sure of; David answers "same bee?" yes/no on two track pieces plus a short clip (~3 s per answer instead of minutes per followed bee); the answers are added to its training labels. About 10 % random candidates are mixed in, to measure how often David overrules the model (acceptance bias, S.49). Built only if the leave-one-window-out score still rises with more train windows on Wed 25.11.; judged on V1 with the same adoption rule. Otherwise it is the "Next" item on the Discussion slide (active learning, S.233–250).
