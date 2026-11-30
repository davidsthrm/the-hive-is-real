# Tracking – every tracker and stitching method we tried, how and why (as of 30.11.2026)

One place for the tracking results: what turns detections into stays, how it is measured, every attempt with its number, why the chosen pipeline is P1, and what limits it. Counterpart of [models.md](models.md) (detectors). Decisions: 67 (frame rate, crowd rule), 78–79 (stay GT, metrics), 83 (P1, click lag, bee scale, censoring), 84 (train-track labels, freeze Thu 26.11.). Working log with dates: [STATUS](../STATUS.md). Numbers: **V1 val only** (2123, seq 063, 0–30 s, 167 hand-clicked stays, detector v1); the test clips T1/T3 are untouched until the one-time test.

## 0. How tracking works (read this first)

What a tracker does, how ByteTrack and the other six work, and how tracks become stays. Each block ends with a **Sprechsatz** (German, for the Q&A). Sources: the pinned Ultralytics 8.4.208 source (`ultralytics/trackers/*.py`, `trackers/utils/matching.py`, `cfg/trackers/bytetrack.yaml`), our `src/tuersteher/tracking.py` and `scripts/33_stays.py`, and the papers named per tracker (arXiv abstracts checked 24.11.2026; the TrackTrack paper could not be retrieved, its mechanism is taken from the Ultralytics implementation). Detector side: [models.md](models.md) §0.

### 0.1 Tracking-by-detection
The detector looks at every frame on its own and knows nothing about time. A dwell time needs *the same bee* across frames, so a tracker gives every detection a **track ID**: in each new frame it decides which detection continues which existing track, which detections start a new track, and which tracks have lost their bee. All trackers here are **tracking-by-detection**: they only link the detector's output (our detector v1, from the cache `data/detections/`), and none of them is trained on our data. They see boxes and confidences only; **no tracker saw image pixels** (the cache holds no appearance features, so ReID was off for all of them; appearance was tested separately, attempt 12).

> **Sprechsatz:** Der Detektor sieht jedes Bild einzeln; der Tracker verbindet die Detektionen über die Zeit zu „dieselbe Biene“. Gelernt ist dabei nur der Detektor – der Tracker ist ein fester Algorithmus, der Bewegung vorhersagt und zuordnet.

### 0.2 The common core: SORT = motion prediction + optimal assignment
SORT (Bewley et al. 2016, "Simple Online and Realtime Tracking", ICIP) is the base of ByteTrack, OC-SORT, BoT-SORT, Deep OC-SORT, TrackTrack and FastTrack. Per frame:
1. **Predict** with a **Kalman filter**: each track keeps a state (in Ultralytics' ByteTrack: box centre x, y, aspect ratio, height, and their velocities) and an uncertainty. Assuming constant velocity, it predicts where the box will be in the next frame; when the matched detection arrives it **updates**: a weighted mix of prediction and measurement, weighted by how uncertain each is.
2. **Cost matrix**: for every pair (predicted track box, detection box) a cost = 1 − IoU of the two boxes (Ultralytics also multiplies the IoU by the detection confidence, `fuse_score`, so cost = 1 − IoU × conf).
3. **Assignment**: the **Hungarian algorithm** (here the equivalent `lap.lapjv`) picks the set of pairs with the lowest total cost, each track and each detection at most once, and rejects pairs above a gate (`match_thresh`). This is the difference to "nearest neighbour": a greedy match lets the first track steal a neighbour's bee; the global assignment solves all bees of the frame together.
4. **Life cycle**: unmatched detections above `new_track_thresh` start new tracks; unmatched tracks become **lost** and are kept `track_buffer` frames (ours 60 = 1 s at 59.94 fps), during which they can be re-found; then they are removed.

> **Sprechsatz:** Jede Spur sagt mit einem Kalman-Filter voraus, wo ihre Biene im nächsten Bild sein müsste; dann werden alle Spuren und alle Detektionen eines Bildes gemeinsam optimal zugeordnet (ungarische Methode), nicht einfach „nächster Nachbar“. Was übrig bleibt, startet eine neue Spur oder wartet eine Sekunde als „verloren“.

### 0.3 ByteTrack (P1): also use the uncertain detections
ByteTrack (Zhang et al. 2022, "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV): earlier trackers threw low-confidence detections away, but those are often real objects that are partly hidden. ByteTrack associates in **two rounds** (`byte_tracker.py`, values of P1):
1. **Round 1:** detections with conf ≥ `track_high` 0.6 against all tracks (including lost ones), cost 1 − IoU × conf, accepted up to `match` 0.7, i.e. IoU × conf ≥ 0.3.
2. **Round 2:** the still **active** tracks without a partner (not the lost ones) against the **low-confidence** detections (0.1 < conf < 0.6), IoU only, accepted at IoU ≥ 0.5. Low-confidence detections never start a track; they only keep an existing one alive. A track without a partner here becomes lost.
3. **Probation:** a track born in the previous frame must now match one of the leftover confident detections (IoU × conf ≥ 0.3), otherwise it is deleted; a new track appears in the output from its second frame on.
4. **New tracks** only from leftover detections with conf ≥ `new_track` 0.7; **lost** tracks are kept 1 s.

Paper values for comparison: 0.6 / 0.7 / 0.1, round 1 IoU × conf ≥ 0.2, round 2 0.5, probation 0.3, 30 frames; Ultralytics' defaults start tracks at 0.25. What P1 does with the detections of V1 (share per confidence band, share from round 2: 5.3 %): [pipeline_facts](../../reports/tracking/pipeline_facts/summary.md).

Why it fits bees: a bee half under a neighbour or at the edge of a crowd gets a low confidence; round 2 keeps following it instead of ending the track, while the strict birth threshold keeps flicker and false alarms from creating tracks. No camera-motion compensation (`gmc none`): the camera is fixed (max 0.7 px shift).

> **Sprechsatz:** ByteTrack ordnet in zwei Runden zu: erst die sicheren Detektionen, dann bekommen Spuren ohne Partner auch unsichere Detektionen – genau die halb verdeckten Bienen am Rand einer Traube. Neue Spuren entstehen nur aus sicheren Detektionen.

### 0.4 What the other trackers change (all tested, [§1b](#1b-why-bytetrack))
| tracker | source | what it changes vs. ByteTrack / SORT | what that means for bees |
|---|---|---|---|
| **OC-SORT** | Cao et al. 2023, "Observation-Centric SORT", CVPR | Kalman assumes straight motion; during an occlusion it runs on its own prediction and drifts. **ORU** (observation-centric re-update) re-fits the filter along a virtual path between the last and the new real detection; **OCM** adds a cost for direction changes (velocity consistency); **OCR** retries unmatched tracks at their last *observed* position | bees turn on the spot, so the direction cost punishes correct matches; at 60 fps occlusions are short. 0.32 |
| **BoT-SORT** | Aharon et al. 2022, "BoT-SORT: Robust Associations Multi-Pedestrian Tracking" | Kalman state with width and height instead of aspect ratio; **camera-motion compensation** (GMC); **ReID** appearance features combined with IoU | fixed camera → GMC useless; ReID off (no pixels in the cache), so it is close to ByteTrack. 0.35 |
| **Deep OC-SORT** | Maggiolino et al. 2023, "Deep OC-SORT: … Adaptive Re-Identification" | OC-SORT + appearance weighted by how reliable the detection is + GMC | without appearance it is OC-SORT with other defaults; appearance would need a bee-specific ReID net (attempt 12: no gain). 0.31 |
| **TrackTrack** | Shim et al. 2025, "Focusing on Tracks for Online Multi-Object Tracking", CVPR (mechanism from the Ultralytics code) | **track-perspective association**: each track looks for its best detection among high, low *and* NMS-suppressed detections, with a multi-cue cost (IoU variant + appearance + confidence + motion angle) solved iteratively; **track-aware initialization**: a new track is only started where it does not overlap an existing one | fewest stays (628) but merges neighbouring bees (precision 0.66): the extra "recovered" detections let a track jump to the neighbour. 0.34 |
| **FastTrack** | Hashempoor & Hwang 2025, "FastTracker", arXiv 2508.14370 (paper targets vehicles; Ultralytics adapts its occlusion part) | a track whose box is largely covered by an active neighbour is marked **occluded**, its Kalman state is **rolled back** to before the occlusion, kept alive longer and re-findable longer; new detections overlapping an active track are suppressed (no ghost IDs) | built for exactly our problem (one object under another), but rolled-back boxes in dense crowds match the wrong bee when it reappears; many fragments (1205 stays). 0.34 |
| **own centroid / mask tracker** | `src/tuersteher/tracking.py`, idea of the IOU tracker (Bochinski et al. 2017, AVSS) | no Kalman filter: at 60 fps a walking bee moves ~2 px per frame while neighbours' centroids are 11–28 px away, so the last position is the prediction; cost = distance between **mask centroids** (gate 12 px, +1 px per lost frame, max 40) or mask overlap; two rounds like ByteTrack | built because diagonal bees have overlapping boxes; ties ByteTrack on mostly tracked (0.37) but cuts stays into twice as many pieces (1541) → share error −0.14 |

(Numbers: best mostly tracked per tracker on V1 before stitching, §1b.)

> **Sprechsatz:** Alle sechs Tracker sind SORT-Varianten für Menschen oder Autos: Kamerabewegung ausgleichen, Aussehen vergleichen, Verdeckungen überbrücken. Bei Bienen hilft davon nichts Messbares – fixe Kamera, alle sehen gleich aus, und sie drehen auf der Stelle –, deshalb der einfachste, ByteTrack.

### 0.5 From tracks to stays (`scripts/33_stays.py`)
1. **On board** = mask centroid inside the ROI polygon (policy rule 2). A track's on-board runs are segments; gaps up to 0.25 s (**flicker**: a missed detection, a centroid wobbling over the line) are bridged.
2. Each segment end is **closed** (crossed the ROI line, clip start/end, image side) or **open** (appeared or vanished on the board).
3. **Global stitching:** every open end is paired with every open start of another segment that begins within 1 s and 20 px of it (no overlap in time; **ends** in the slit band are never extended, because one bee going in and another coming out stand on the same spot; a start there may still be joined to an end further down). The two limits are hard gates; there is no cost threshold. All candidate pairs are solved at once by a minimum-cost assignment (`lap.lapjv`, cost = distance / 20 px + gap / 1 s), so each end and each start is used at most once, as many links as possible first and among those the cheapest: the same optimal-assignment idea as inside the tracker, but over the whole clip instead of frame by frame ("offline"). How many links and a spot check of them (25 of 45 decidable train pairs the same bee, 56 % [41–69], mostly uncertainty-sampled): [pipeline_facts](../../reports/tracking/pipeline_facts/summary.md).
4. Remaining open ends get a **type** (decision 115). The checks run in this order, and an end counts as **observed only with positive evidence**:
   1. **Fragment:** another piece starts (for an end) or ends (for a start) within **1 s and 1 bee length** (40 px in 2123). The track broke and the bee goes on, so the end is **censored** and the start is **no arrival**. The 1 s is the tracker's own buffer, and one bee length is how far a bee gets in that time. The pieces are *not* joined, because in a crowd the next piece may belong to a neighbour.
   2. **Slit band:** within **1.5 bee lengths** (60 px) below the ROI top edge. An end there means entered the hive (observed), a start means came out of the hive (arrival). All 79 bees hand-followed into the hive (V1 + TR01–TR03) vanish within this band, with a median of 1.07 bee lengths (`reports/tracking/censoring_audit/`).
   3. **Front-edge band:** within **1 bee length** (40 px) of the ROI front edge. An end there means left the board over the edge (observed), a start means came onto the board (arrival).
   4. **Crowd:** ≥ 2 other bees within 40 px. The end goes **into the crowd** (censored) and the start comes **from the crowd** (no arrival).
   5. Otherwise the end is `lost` (censored, decision 83) and the start `appeared` (arrival).

   Crossing the ROI line elsewhere, the image side and the clip start and end are closed ends, typed as before.

   All distances scale with the bee size: in 2125 a bee is 60 px instead of 40 px, so there everything is ×1.5. The flags are `33_stays.py --frag-gap-s 1 --frag-dist 40 --hive-px 60 --front-px 40` (run through `50_share.py --variant C3`). The defaults (off) reproduce the frozen P1 stays byte-identically.

   On the 2123 arrivals the ends split as follows: fragment 65 %, over the edge or the board line 18 %, into the hive 9 %, crowd 3 %, lost 3 %, the rest image side or clip end. Censored: 73 % (2125: 83 %).
5. Duration = frames / 59.94. The stays then go to the survival analysis: **Kaplan–Meier** estimates the probability S(t) that a stay lasts longer than t, using censored stays as "at least this long" (they count as at risk until their last sighting, never as an end); the **share of lingering stays** = S(τ). τ comes from a two-process (passing vs. lingering) mixture fit ([research_lingering.md](../research/research_lingering.md), `src/tuersteher/survival.py`).

> **Sprechsatz:** Aus Spuren werden Aufenthalte: Schwerpunkt im Brett-Polygon, kurzes Flackern überbrückt, dann werden abgerissene Stücke offline wieder zusammengesetzt – höchstens 1 s und 20 px Lücke, global optimal. Ein Ende zählt nur mit Beleg (Flugloch-Band, Vorderkante, Brettlinie); reißt die Spur ab und beginnt daneben ein neues Stück, zählt das als „mindestens so lang“ (zensiert), und Kaplan–Meier rechnet damit den Anteil der Verweiler.

### 0.6 Learned linking: identity embedding and link model (tried, not adopted)
Both try to decide better than distance alone whether "piece A ends, piece B starts" is the same bee. Both learn only from **train** sequences (S.46) and are judged on V1.
- **Identity embedding with a triplet loss** (`scripts/36e_bee_identity.py`, after Bozek et al. 2021, Nat Commun): a small CNN (4 conv blocks) turns a 64 × 32-px crop of one bee (grey, background masked, rotated to the body axis) into a 64-number vector. Training uses **triplets**: an *anchor* crop, a *positive* (the same track 0.5–2 s later) and a *negative* (the nearest other bee at that moment); the **triplet loss** pushes the anchor at least a margin (0.2) closer to the positive than to the negative. After training, "same bee?" = small distance between vectors. Judged by **AUC** = the probability that a random same-bee pair is closer than a random neighbour pair (0.5 = chance, 1 = perfect). Result: AUC 0.60–0.66, *below* untrained raw pixels (0.65–0.74); the loss fell to almost 0 because the CNN memorised the pseudo-pairs, which already contained P1's identity swaps. In the stitching: 0.44 → 0.44–0.455, not kept. Why it failed: the labels came from the tracker whose errors it was meant to fix; Bozek et al. trained on validated trajectories.
- **Link model = logistic regression** (`scripts/36f_link_model.py`, `src/tuersteher/linking.py`, decisions 84–87): 13 interpretable features per candidate (gap in time, distance, distance to where A's motion predicts it, speeds, direction agreement, area ratio, confidences, distance to the slit, number of alternative partners) → probability "same bee" = sigmoid of a weighted sum. Labels from David's hand-clicked train windows and his yes/no answers to the least certain candidates (**active learning**, S.248: ask where the model is unsure, ~15 % random questions to measure bias). Checked by **leave-one-sequence-out**: train on all but one train sequence, test on the left-out one, so the score is not inflated by neighbouring frames. **Why logistic regression and not a bigger model:** a few hundred labels, the weights can be read (S.48), and it cannot memorise the way the triplet CNN did. Result: 300 answers (177 usable), leave-one-sequence-out AUC 0.30–1.00 (some held-out sequences had only a handful of labelled links, so single AUCs are noise), on V1 mostly tracked 0.455 vs. 0.437, below the +0.04 adoption bar → not adopted (decision 87).

- **Update 25.11., with all hand-followed train bees** (TR01–TR03: 255 bees, 36 bee-minutes, decision 84): *why we clicked them:* the first identity network learned from P1's own tracks and so copied P1's mistakes; clean examples of "the same bee seconds later" and "its neighbour" can only come from a person. *How it was kept cheap:* 10-s windows at the start of train sequences, only bees already on the board in the first frame, 15–20 bees per window would have been enough (an unfollowed bee is left out, never a wrong label). *Click lag:* while the video plays, the hand trails the bee by ~0.25 s, so every waypoint clicked during playback is moved back 15 frames before it becomes a label. *What the models made of it:* the identity network (7,808 clean triplets, two seeds) now tells a bee from its nearest neighbour with AUC 0.80 / 0.83 after 0.5 s, the first learned method above raw pixels (0.74), and the score rose with every window clicked (0.66 → 0.76 → 0.80–0.83); the link model got 1,079 labels (leave-one-sequence-out AUC ~0.8 on the clicked sequences). *What it won on V1:* nothing measurable: both tie with P1 in the final race (§1c, decision 93). Neighbours from above look almost the same, and a bee hidden under another is not visible to any model.

> **Sprechsatz:** Wir haben zweimal versucht, „dieselbe Biene?“ zu lernen: ein Netz, das Bienen am Aussehen wiedererkennt, und eine logistische Regression über 13 Merkmale wie Abstand und Richtung. Beide brachten weniger als eine Standardabweichung – bei Bienen, die gleich aussehen und sich verdecken, fehlt die Information, nicht das Modell.

### 0.7 CoTracker3: following points instead of boxes (tried twice, not adopted)
**What it is:** CoTracker3 (Karaev et al. 2024, Meta) is a *point tracker*: give it a pixel in one frame and a transformer follows that pixel through the next frames, jointly with many other points, and also guesses where a point is while it is hidden. A box tracker like ByteTrack instead decides which detection in the next frame belongs to which track. **Why we tried it:** it is state of the art for following points through occlusion, and our main failure is bees hidden under other bees; a colleague reported 77 % instead of 55 % single-ID coverage with it on 50 of his tracks. **How we used it** (`32_track.py --tracker cotracker`, `src/tuersteher/cotrack.py`, weights `data/archive/models/cotracker3/`, GPU of the Mac): (a) *as motion model:* one point per tracked bee, carried 16 frames, replaces ByteTrack's straight-line guess, detections are still matched every frame; (b) *the point owns the identity* (the colleague's scheme): within 16 frames a bee is where its point is, the detector only re-anchors the point every 16 frames and adds points for new bees. The board strip is cut into two overlapping tiles so CoTracker's 384 × 512 input keeps bees at almost full size. **What it gave:** its motion is excellent (after 16 frames the point lands 1.7 px from the bee's next detection, against 3.8 px for "did not move"), but on V1 neither variant beats P1 (21 settings; final race: motion model ΔF1 −0.022, point owns identity ΔF1 +0.002 but share error −0.28 against −0.06); on the colleague's own metric we get 0.62 against ByteTrack's 0.61. **Why not:** bees walk slowly, so motion was never the problem; when one bee covers another, the point follows the visible bee on top. It would also add a second neural network (S.76) and a GPU.

> **Sprechsatz:** CoTracker3 folgt Punkten statt Boxen und ist darin hervorragend – nach 16 Bildern liegt der Punkt 1,7 Pixel neben der Biene. Geholfen hat es trotzdem nicht: Bienen sind nicht zu schnell, sie verstecken sich untereinander, und dann wandert der Punkt auf die obere Biene.

### 0.8 Flying bees (filter tested, minimum stay kept)
A stay starts when a bee touches the board (stay protocol v1, decision 74), but the detector also finds bees in the air: they were labelled as `bee` with a `flying` flag, and the detector has one class. **Tried:** a landing rule (`33_stays.py --fly-speed`): a detection counts as airborne while the track's median speed over 7 frames is above a threshold (150–600 px/s), so a stay starts at the landing. **Result:** at 300 px/s it marks 11 landings on V1, 1 of them at one of the 3 clicked landings; mostly tracked 0.41–0.45, no gain, because the tracker never follows a real flight and hovering pieces are slow. A perfect filter (oracle) would move F1 by only +0.01. **Kept instead:** the 0.25-s minimum stay (decision 87): flight pieces are 0.2-s fragments, and the τ fit uses the same population. **Next:** a `flying` class in the detector needs more labels (18 flagged bees in 3,154).

> **Sprechsatz:** Fliegende Bienen erkennt der Detektor mit; ein Geschwindigkeitsfilter fand die Landungen nicht zuverlässig. Weil Flugstücke nur Bruchteile einer Sekunde dauern, filtert die Mindestdauer von 0,25 s sie heraus – und an V1 ändert selbst ein perfekter Filter das Ergebnis kaum.

## The final method in one paragraph (tracker frozen 26.11., decisions 83, 87, 93; stay typing decision 115)
1. **Detector v1** (YOLO26s-seg) finds every bee as a box and a mask.
2. **ByteTrack** links the boxes frame to frame: a track starts at confidence 0.7, follows down to 0.6 and waits 1 s for a lost bee.
3. A bee is on the board while its mask centre is inside the ROI.
4. Pieces of one bee are re-joined offline when one ends and the next starts within 1 s and 20 px. An end at the hive slit is never extended.
5. An end counts as observed only in the slit band (1.5 bee lengths), in the front-edge band (1 bee length) or at the board line. A break with a new piece nearby, a crowd or a lost track is right-censored ("at least this long"). Stays under 0.25 s are dropped.
6. τ = 4.5 s, from a two-process fit on the non-test 2123 data, splits passing from lingering. The share of lingering arrivals comes from Kaplan–Meier.

On V1: lingering F1 0.69 [0.62, 0.74], share error −0.09 [−0.22, +0.04], 40 % of the bees mostly tracked. Why this and nothing fancier: §1b (tracker choice), §1c (final race), §3 (every attempt). §1c and §3 were scored at the time with τ 12 s and the earlier slit strip; their absolute share numbers are superseded. The race was rerun on 30.11. with this typing and τ 4.5 s (val V1 only, `reports/tracking/final_race_C3/`, decision 92 rule, share = headline estimator), plus BoT-SORT, OC-SORT, TrackTrack and default ByteTrack, each with the same stitching. **On the share P1 is closest to the hand value** (error −0.09); no candidate is better beyond the paired interval, most tie (−0.10), OC-SORT is worse (−0.22). **On lingering F1 one candidate now passes rule step 1:** CoTracker3 as the motion model, 0.72 vs. 0.69, paired Δ +0.035 [+0.002, +0.069], with a larger share error (−0.16). At τ 12 s the same candidate was worse (Δ −0.022). The lower bound sits at the edge, after 10 comparisons one such hit is expected by chance, and the candidate adds a GPU point-tracking model to the chain (S.76). Whether P1 stays is David's decision (open-questions.md).

## The product pipeline: P1
`32_track.py` ByteTrack (track_high 0.6, new_track 0.7, match 0.7, buffer 1 s, no GMC) → `33_stays.py`:
- on-board runs (ROI v1, mask centroid), flicker 0.25 s
- **global stitching** (gap 1 s, 20 px, no overlap, never from an end in the slit band)
- typing as in §0.5: fragment rule, slit band 60 px, front edge 40 px, crowd rule k = 2 / d = 40 px; everything without evidence is **right-censored**

→ `36_eval_stays.py`.

| metric (95 % bootstrap interval over stays) | V1 (val 2123) | T1 (test 2123) | T3 (test 2125) |
|---|---|---|---|
| mostly tracked (one predicted stay covers ≥ 80 % of the clicked stay) | **0.40** | 0.33 | 0.37 |
| pieces per clicked stay, median | 4 | 5 | 4 |
| **lingering F1 at τ 4.5 s, stays ≥ 0.25 s**, positive = lingering | **0.69 [0.62, 0.74]**, precision 0.63, recall 0.76 | 0.66 [0.62, 0.70] | 0.76 [0.71, 0.82] |
| chance (call every bee lingering), 2p/(1+p) | 0.48 | 0.45 | 0.40 |
| share of lingering arrivals, Kaplan–Meier, predicted − true | **−0.09 [−0.22, +0.04]** (0.83 vs. 0.92) | −0.14 [−0.24, −0.03] | +0.03 [−0.14, +0.18] |
| clicked stays | 167 | 288 | 159 |

The test clips were scored with this typing after the first test ([test_results.md §0](../results/test_results.md)). The click-lag correction (15 frames) changes nothing (±0.01).

**Bulk runs (23.11.):** P1 tracked the three contiguous non-test 2123 runs as whole timelines (seq 15–29, 35–66, 72–89; 23,213 stays with the frozen typing, 35,433 with the typing of §0.5, which keeps fragments as separate stays) for the τ fit (`scripts/40_survival.py`). For these 16-min runs the global stitching in `33_stays.py` is solved per independent group of candidate pairs instead of one dense matrix (10⁸ pairs, ~10 GB); the stays are byte-identical on V1 for four settings. The freeze and one-time test run P1 through `scripts/36g_final_test.py` (dry run on V1 reproduces the table above).

## 1. How tracking is measured
Hand-clicked stays (stay protocol v1), not per-frame track GT (decision 76), so HOTA/IDF1 are not computable (decision 79). Per clicked stay: the best-matching predicted stay (spatial gate 40 px ≈ 1 bee, temporal IoU) → **mostly tracked** = covered >= 80 % (MOT16 convention, as in Bozek et al. 2018), plus lingering precision/recall/F1/AP, dwell-time error and the share of lingering stays (Kaplan–Meier with censoring). Since 22.11. a stay that runs past the scored window is cut at its real position (before: a straight line, which penalised long stays: +8 points for every tracker), and "not over-merged" (tIoU >= 0.5) keeps stitched stays of two bees from counting.

## 1b. Why ByteTrack
Best setting per tracker on V1 before stitching (456 runs in `reports/tracking/search_V1/trackers.csv`):

| tracker | runs | mostly tracked | F1 | precision | share error | predicted stays |
|---|---|---|---|---|---|---|
| own centroid tracker | 192 | 0.371 | 0.71 | 0.81 | −0.14 | 1541 |
| **ByteTrack** | 72 | **0.365** | 0.66 | 0.76 | **+0.00** | **674** |
| BoT-SORT | 24 | 0.353 | 0.67 | 0.71 | −0.03 | 778 |
| FastTrack | 24 | 0.341 | 0.67 | 0.74 | −0.08 | 1205 |
| TrackTrack | 72 | 0.341 | 0.62 | 0.66 | +0.04 | 628 |
| OC-SORT | 48 | 0.323 | 0.58 | 0.64 | −0.03 | 840 |
| Deep OC-SORT | 24 | 0.311 | 0.62 | 0.74 | −0.11 | 1479 |

- **Mostly tracked does not decide it:** the top five lie within 0.03, less than one standard error (~0.04 at n = 167). The deciding numbers are the stakeholder output and the fragmentation.
- **ByteTrack keeps the share right and the stays whole:** share error +0.00 with 674 stays, against −0.14 and 1541 stays for our own tracker, whose many short pieces make bees look like passers-by. After the same stitching the own tracker (P2) reaches 0.47 but precision 0.59 and share −0.24; ByteTrack (P1) 0.44, precision 0.78, share −0.02. These share errors are the all-stays estimator (b), which the race used; on the headline estimator (a) P1's V1 error is −0.06 [−0.25, 0.15] (decision 89), and on stays with an observed start P1 also beats the cut variants (−0.14 vs. −0.50), so the choice holds.
- **Why it suits bees:** it matches by box overlap plus a motion prediction, in two rounds: confident detections first, then the low-confidence ones. Bees in crowds and half under a neighbour get low confidence; ByteTrack keeps following them instead of dropping them.
- **Why not the others:** appearance trackers (Deep OC-SORT, BoT-SORT with ReID) rely on features learned on people (in our runs ReID was off, because the detection cache holds no pixels, §0.1), and all bees look alike, so appearance adds little (our own bee-identity network confirmed it, attempt 12). Camera-motion compensation is useless with a fixed camera. OC-SORT assumes smooth, almost straight motion; bees turn on the spot. TrackTrack makes few stays but merges bees (precision 0.66).
- **Simple first** (lecture S.30, S.76): no extra model, deterministic, fast, part of Ultralytics, so it adds no maintenance burden.

## 1c. Final race (decision 92 rule, decision 93 result)
**Rerun with the stay typing of decision 115 (30.11.):** The race was rerun on 30.11. with this typing and τ 4.5 s (val V1 only, `reports/tracking/final_race_C3/`, decision 92 rule, share = headline estimator), plus BoT-SORT, OC-SORT, TrackTrack and default ByteTrack, each with the same stitching. **On the share P1 is closest to the hand value** (error −0.09); no candidate is better beyond the paired interval, most tie (−0.10), OC-SORT is worse (−0.22). **On lingering F1 one candidate now passes rule step 1:** CoTracker3 as the motion model, 0.72 vs. 0.69, paired Δ +0.035 [+0.002, +0.069], with a larger share error (−0.16). At τ 12 s the same candidate was worse (Δ −0.022). The lower bound sits at the edge, after 10 comparisons one such hit is expected by chance, and the candidate adds a GPU point-tracking model to the chain (S.76). Whether P1 stays is David's decision (open-questions.md). The table below is the original race at τ 12 s.

`scripts/36i_final_race.py`: every remaining candidate against P1 on the same resampled video (paired block bootstrap, 3-s blocks by the stay's middle frame, 2,000 draws), τ 12 s, stays ≥ 0.25 s. Rule fixed before the race: lingering F1 decides beyond the paired interval, then the share error, then simplicity.

| candidate | lingering F1 | Δ F1 vs P1 [paired 95 %] | share error | verdict |
|---|---|---|---|---|
| **P1** | **0.72** | – | +0.008 | **winner** |
| P1 + link model (TR + answers) | 0.72 | +0.004 [+0.000, +0.014] | +0.011 | tie |
| P1 + identity network (seed 0 / 1) | 0.72 | +0.004 / +0.000 | +0.007 / +0.004 | tie |
| CoTracker3, point owns the identity | 0.72 | +0.002 [−0.045, +0.101] | −0.083 | tie |
| CoTracker3 as motion model | 0.70 | −0.022 [−0.102, −0.005] | −0.030 | worse |
| own centroid tracker + stitching | 0.59 | −0.131 [−0.197, −0.054] | −0.148 | worse |

Share error here = all stays (the tie-break of decision 92). On the **headline share** of decision 89 (arrivals > 0.25 s, true 0.63) the order is the same and clearer: P1 −0.06, link model −0.05, identity −0.06 / −0.07, CoTracker as motion model −0.16, CoTracker point-owns-identity −0.28, own tracker −0.35.

Absolute intervals of the block bootstrap are wide ([0.51, 0.83] for P1) because neighbouring stays share crowds and errors; the paired differences are narrow because those shared errors cancel. The slides quote the unit bootstrap of the scorer ([0.64, 0.79]), the same method the one-time test uses, and name the block width as the honest uncertainty in the Discussion.

## 2. Diagnosis: why bees get lost (`scripts/36d_track_diagnosis.py`)
- The detector finds the bee (conf >= 0.25, 15 px) in >= 80 % of its frames for **84 %** of the stays; some track is on the bee for **78–91 %**, but **one** track for only **25–31 %**.
- At track deaths the neighbour takes over the bee's spot (44–72 %). The spot then holds a **normal-size** mask in 73 % of the cases and a merged double-size mask in only 15 %: mostly **one bee hides the other**, and the camera sees only the top one.
- Oracle: perfect stitching of today's track pieces would reach only **31–50 %**, because the pieces themselves already mix bees. This is the ceiling of any method that only re-joins pieces.
- 140 of 167 clicked bees move more than one bee length; hand clicks trail a moving bee by 0.25 s (absorbed by the 40 px gate).

## 3. Every attempt (in the order made; mostly tracked, not over-merged)
| # | attempt | result | verdict | source |
|---|---|---|---|---|
| 1 | ByteTrack, Ultralytics defaults (first scorer) | 0.26 | start | `reports/archive/tracking/grid_V1/` |
| 2 | fair scorer (stays cut at their real position) | 0.34 | kept | `search_V1/race/` |
| 3 | 152 settings of 7 trackers (ByteTrack, OC-SORT, Deep OC-SORT, BoT-SORT, TrackTrack, FastTrack, own) × thresholds, buffers; ~750 random combinations | 0.37 (own centroid 0.371, ByteTrack 0.365 at confidence 0.6) | ByteTrack kept, see §1b | `search_V1/trackers.csv` |
| 4 | own tracker: mask centroids / mask overlap (`src/tuersteher/tracking.py`) | 0.34–0.37 | no gain | `search_V1/trackers.csv` |
| 5 | merge-aware mask tracker (keep templates while bees touch) | 0.35, F1 0.47 | dead end | STATUS |
| 6 | loose stitching (30–40 px, across the slit) | ≤ 0.34 | dead end: merges different bees | `search_V1/trackers.csv` |
| 7 | detector NMS 0.8 / 0.9 / NMS-free head | ≤ 0.41 | dead end: duplicates | [models.md](models.md) |
| 8 | **tight stitching** (1 s, 20 px, never across the slit) | **0.44**, share −0.02 (b; headline (a): −0.06) | **P1** | `search_V1/ladder/` |
| 9 | own centroid tracker + tight stitching (P2) | 0.47, precision 0.59, share −0.24 | side path | `search_V1/ladder/` |
| 10 | cut tracks at jumps / at the slit, then stitch | 0.46–0.49, share −0.29 / −0.58 | side path | `search_V1/cuts.csv` |
| 11 | two trackers must agree (P1 × P2) | 0.42, precision 0.88 | dead end | STATUS |
| 12 | learned bee identity (triplet CNN on train-sequence tracks) / raw-pixel appearance in the stitching | 0.44 / 0.455 | no real gain | `reports/archive/tracking/identity/` |
| 13 | hidden-bee witness (same neighbour at both ends, up to 8 s) | 0.31–0.41 | dead end | `search_V1/more/` |
| 14 | forward × backward tracking consensus | 0.38–0.43 | dead end | `search_V1/more/` |
| 15 | split merged masks (2-means) | 0.34–0.41 | dead end: false bees | `search_V1/more/` |
| – | start tracks only at confidence 0.8 | 0.25–0.32 | dead end: bees never restart | STATUS |
| 16 | learned link model (logistic regression, 13 features) from 300 yes/no answers on train sequences (`36h`, `36f`) | 0.455 inside P1's gates (F1 0.77, share −0.01); 0.38–0.42 with loose gates | below the +0.04 bar: P1 stays | `reports/archive/tracking/linking/` |
| 16b | link model `link_lr_v2` with the hand-followed train tracks (TR01 87 + TR02 27 bees → 628 more labels, 805 in total, 227 same bee; leave-one-sequence-out AUC on the TR sequences 0.80 / 0.76) | lingering F1 at τ 12: 0.72 [0.65, 0.79] = P1, share +0.01, mostly tracked 0.443 vs 0.437 | no gain: inside P1's tight gates few ambiguous joins are left | `reports/archive/tracking/linking/` |
| 12b | bee identity network on clean pairs from the hand-followed train bees (3,036 triplets from TR01/TR02, `36e --from-gt`) in P1's stitching | V1 pair AUC 0.76 / 0.70 / 0.64 at 0.5 / 1 / 2 s (track-trained 0.66 / 0.63 / 0.60, raw pixels 0.74 / 0.69 / 0.65); lingering F1 0.72, share +0.00, mostly tracked 0.455 | no gain beyond noise: clean labels fixed the network, but appearance barely separates neighbouring bees | `reports/archive/tracking/identity/` |
| 12c | identity network on clean pairs from all 255 hand-followed train bees (TR01–TR03, 7,808 triplets, seeds 0 and 1) | neighbour AUC 0.80 / 0.74 / 0.68 (seed 0) and 0.83 / 0.77 / 0.71 (seed 1) at 0.5 / 1 / 2 s, first learned method above raw pixels (0.74 / 0.69 / 0.65); final race: ties with P1 | tie → P1 (decision 93) | `reports/tracking/final_race/` |
| 16c | link model `link_lr_v3` (1,079 labels: 255 hand-followed train bees + ~300 answers) | final race: ΔF1 +0.004 [+0.000, +0.014], share tie | tie → P1 (decision 93) | `reports/tracking/final_race/` |
| 17 | CoTracker3 (Meta, Karaev et al. 2024) as the motion model: a point per tracked bee, carried 16 frames on the GPU, then matched to the detections in two rounds (`32_track.py --tracker cotracker`, `src/tuersteher/cotrack.py`); 17 settings (gates 6/10/15 px, lost gate 10/20/25 px, low-confidence round on/off) × with/without P1 stitching | lingering F1 at τ 12: best 0.70 [0.61, 0.78] vs ByteTrack 0.71 / P1 0.72; mostly tracked ≤ 0.365 vs 0.437 | dead end: its motion prediction is excellent (after 16 frames 1.7 px from the next detection vs 3.8 px for "didn't move"), but bees move slowly, so motion was never the problem; a point on a hidden bee follows the bee on top | `reports/archive/tracking/cotracker/` |
| 17b | CoTracker3, "point owns the identity" (a colleague's scheme, 25.11.: re-anchor the point on a detection every 16 frames, detections only fill the rows; `--set mode=point`), gates 10/15 px, buffer 1/2 s | lingering F1 0.72 [0.64, 0.80] (= P1), share −0.08 to −0.13, mostly tracked ≤ 0.38, mean single-ID coverage 0.62 (ByteTrack 0.61; the colleague reports 0.77 vs 0.55 on 50 own tracks) | dead end: same F1 as P1, worse share | `reports/archive/tracking/cotracker/` |
| – | landing rule: airborne while median speed > 150–600 px/s (`33_stays.py --fly-speed`), stays start at the landing | 0.41–0.45, share −0.11 to −0.02 | dead end: finds 0–1 of 3 clicked landings, 1–3 of 8 take-offs; the tracker never follows a real flight, hovering pieces are slow | `reports/archive/tracking/flight/` |
| 18 | **A1, after the test (decision 103):** cut tracks where a contact with a neighbour ends (`33_stays.py --cut-contact`, idTracker / DeepLabCut principle), then link the fragments globally with the identity network | best ΔF1 −0.003 [−0.029, +0.020]; with 20-px contacts share −0.26 | tie or worse | `reports/tracking/attempts_v2/` |
| 19 | **A2:** identity-aware relinking over 2–3 s with distance growing by 10–20 px/s (AFLink idea) | F1 0.43–0.57 | worse: the wider search joins different bees | same |
| 20 | **A3:** appearance inside the frame-to-frame assignment: per-detection vectors (`36m_det_embeddings.py`) as a veto or penalty in BoT-SORT's association (`--tracker reid`, `src/tuersteher/reidtrack.py`); control without appearance | vectors separate same bee vs. neighbour frame to frame with AUC 0.98; best ΔF1 −0.016 [−0.069, +0.082]; control MT 0.47 but F1 0.67 | tie or worse: a hidden bee has no detection, so the veto only trades a swap for a break | same |
| 21 | **A4/A5:** slit end rules (narrower hive band; "into the hive" only with visible movement) | share 0.89–0.97 vs true 0.63 | not adopted; shows the share hinges on start/end typing at the slit (0.33–0.97 on the same tracks) | `attempts_v2/slit_rules/` |
| 22 | **round 2 after a deep literature search (decisions 108–110):** B5 unambiguous hidden-bee linking (anTraX), B1 hidden-bee links with identity check, B2 forward/backward disagreement censored (BiVOSIA) | B5 ΔF1 ±0.000 (only 16 unambiguous cases in 33 s); B1 −0.12 to −0.16; B2 −0.049, share −0.009 | none adopted: almost every occlusion in the crowd involves several bees | `attempts_v2/` |
| 23 | B3 share from the count autocorrelation without tracking (M/G/∞ queue) | S(12) 0.09; remaining-stay curve far below the hand one | not adopted: the count follows visible, not present bees | `reports/share/counts_estimator/` |

Robustness of P1: one-step changes of each parameter 0.32–0.44; board halves left 0.52 / right 0.37 (denser).

## 4. Limits and what's next
- With this detector the limit is **hidden bees**, not the tracker: the information is in the video for 78–91 % of the stays, but no rule recovers the identity once one bee covers another.
- Published hive trackers get further only with identity models trained on **validated** trajectories: Bozek et al. 2021, ~79 % of trajectories over 5 min (inside the hive, other metric); Bozek et al. 2018, 46 % mostly tracked over 5 min, 71–74 % over 2 min ([research_lingering.md](../research/research_lingering.md) §6).
- **Flying bees** (24.11.): a perfect flight filter (oracle: drop every predicted stay with no clicked bee behind it) leaves V1 at mostly tracked 0.437, F1 0.77, share error −0.01: flights are short fragments (median 0.2 s) that the 0.25 s minimum stay of the τ fit already removes; real landings are rare at 2123 (3 of 167 clicked stays). They are over-represented among link candidates (26 % of random questions in `36h`), because one flight breaks into many tiny pieces. A proper fix needs a `flying` class in the detector, but only 18 of 3,154 train bees carry the flag (policy v1.2 rule 8): more labels first (S.83), a next step.
- Our detector never saw separated bees in crowds (crowds greyed in the labels, decision 41/56).
- Next (decision 84, running): hand-clicked train tracks → identity and link model on clean labels, adopted only if > 0.04 better than P1 on V1. After that: crowd instance labels for a detector v2.
- Built 24.11. (decision 86): `scripts/36h_link_questions.py`, the yes/no question app for the active-learning loop below; its answers feed `36f --train` next to the clicked train windows.
- Optional, if David has time before the freeze (decision 85): **active-learning loop for the link model** on train sequences only. The link model proposes the links it is least sure of; David answers "same bee?" yes/no on two track pieces plus a short clip (~3 s per answer instead of minutes per followed bee); the answers are added to its training labels. About 10 % random candidates are mixed in, to measure how often David overrules the model (acceptance bias, S.49). Built only if the leave-one-window-out score still rises with more train windows on Wed 25.11.; judged on V1 with the same adoption rule. Otherwise it is the "Next" item on the Discussion slide (active learning, S.233–250).
