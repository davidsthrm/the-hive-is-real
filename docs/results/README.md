# Results tracker – Die Türsteher

The headline numbers for the slides in one place, each with its interval, n, source file and a plain explanation. The method docs hold the details ([models.md](../method/models.md), [tracking.md](../method/tracking.md), [survival.md](../method/survival.md), [evaluation_plan.md](../method/evaluation_plan.md)); this page links to them instead of copying them. **Status 30.11.2026:** stay typing of decision 115 (fragment rule, slit band 1.5 bee lengths, front-edge band 1 bee length), τ 4.5 s; val and test clips scored with it ([test_results.md §0](test_results.md)); detector numbers from the first test (25.11.) unchanged.

How to read a number: value [95 % interval] (n, source). Positive class for precision/recall/F1 = **lingering** (stay longer than τ). "V1" = val clip 2123 seq 063, 0–30 s, 167 hand-clicked stays; val only drives decisions ([evaluation protocol](../method/evaluation_plan.md#evaluation-protocol-binding-for-the-whole-project)).

## 1. The question (Intro)
How long does each bee stay on the landing board, and which share of bees lingers instead of passing? We measure *how long*, never *what* a bee does. Output for the beekeeper: the share of lingering bees over the day. Literature and definition: [research_lingering.md](../research/research_lingering.md).

## 2. Seeing the bees: detector v1 (Method / Results)
| number | value | source |
|---|---|---|
| val AP50, YOLO26s-seg, 40 hand-labelled train frames | **0.984** [0.980, 0.989] | [models.md](../method/models.md) §top |
| non-learning baseline (background median + blobs) | 0.64 | [models.md](../method/models.md) |
| speed on the Mac CPU | 0.102 s per frame (p50, batch 1) | [models.md](../method/models.md) |

**Why:** every later step needs one mask per bee; the baseline shows what no learning gives (S.30). **What we won:** sitting bees and touching bees are found, which the baseline misses.

## 3. Following the bees: tracking (Method / Results / Discussion)
**Product pipeline P1** has three parts:
- **ByteTrack:** a track starts at 0.7, follows down to 0.6 and keeps a lost bee for 1 s.
- **Tight stitching:** pieces ≤ 1 s and ≤ 20 px apart are joined; an end at the hive slit is never extended.
- **Stay rules** ([tracking.md §0.5](../method/tracking.md)):
  - on board = mask centre in the ROI
  - an end is observed only in the slit band (1.5 bee lengths), in the front-edge band (1 bee length) or at the board line
  - a break with a new piece within 1 s and 1 bee length, a crowd or a lost track is censored ("stayed at least this long")
  - stays < 0.25 s are dropped

Why ByteTrack: [tracking.md §1b](../method/tracking.md).

| τ 4.5 s, stays ≥ 0.25 s | V1 (val) | T1 (test 2123) | T3 (test 2125) | source |
|---|---|---|---|---|
| lingering F1 [95 %] | **0.69** [0.62, 0.74] | 0.66 [0.62, 0.70] | 0.76 [0.71, 0.82] | `reports/test/c3_after_test/` |
| chance: call every bee lingering | 0.48 | 0.45 | 0.40 | same |
| mostly tracked: one track covers ≥ 80 % of the stay | 0.40 | 0.33 | 0.37 | same |
| pieces per stay, median | 4 | 5 | 4 | same |
| share of lingering arrivals, predicted − true | −0.09 [−0.22, +0.04] | −0.14 [−0.24, −0.03] | +0.03 [−0.14, +0.18] | same |

**The story in one line:** per bee we follow only about a third to 40 % through their whole stay, yet the lingering verdict is 21–37 points above chance and the share is within 3–14 points of the hand value on three clips. A break is censored ("at least this long"), not counted as leaving.

### 3.1 What we tried, why, and what it gave (all on V1; full table in [tracking.md §3](../method/tracking.md))
§3.1–3.5 were scored at the time with τ 12 s and the earlier slit strip; their absolute share numbers are superseded (decision 115). The race was rerun on 30.11. with this typing and τ 4.5 s (val V1 only, `reports/tracking/final_race_C3/`, decision 92 rule, share = headline estimator), plus BoT-SORT, OC-SORT, TrackTrack and default ByteTrack, each with the same stitching. **On the share P1 is closest to the hand value** (error −0.09); no candidate is better beyond the paired interval, most tie (−0.10), OC-SORT is worse (−0.22). **On lingering F1 one candidate now passes rule step 1:** CoTracker3 as the motion model, 0.72 vs. 0.69, paired Δ +0.035 [+0.002, +0.069], with a larger share error (−0.16). At τ 12 s the same candidate was worse (Δ −0.022). The lower bound sits at the edge, after 10 comparisons one such hit is expected by chance, and the candidate adds a GPU point-tracking model to the chain (S.76). Whether P1 stays is David's decision (open-questions.md).

| step | why we did it | how it works | what it won |
|---|---|---|---|
| fair scorer | the first scorer drew long stays as straight lines past the window | cut each stay at its real position | 0.26 → 0.34 mostly tracked: a measuring error, not a tracker gain |
| 456 settings of 7 trackers | find the best off-the-shelf tracker | thresholds × buffers on V1 | top five within 0.03; ByteTrack keeps the share right (§1b) |
| tight stitching (P1) | tracks break when one bee covers another | join a piece that ends with one that starts close by | 0.37 → 0.44 |
| diagnosis | why bees get lost | check detections, tracks, deaths | the detector sees the bee in 84 % of stays; the limit is bees hidden under bees |
| click-lag correction | the hand trails a moving bee by ~0.25 s | shift playback clicks back 15 frames | ±0.01: our clicks are accurate enough |
| ~300 yes/no answers (active learning) | following all bees of a window was estimated at hours (measured later: ~20 min); a yes/no takes seconds (median 7 s) | the app asks about the joins the model is least sure of | a link model, but no gain on V1 |
| 255 hand-followed train bees (TR01–TR03, 36 bee-minutes) | clean examples of "same bee" vs "neighbour" | train the link model and an identity network on them | identity network now tells a bee from its neighbour better than raw pixels (AUC 0.80–0.83 vs 0.74 after 0.5 s); lingering verdict unchanged |
| CoTracker3 (two variants, 21 settings) | a state-of-the-art point tracker, a colleague's tip | carry a point per bee through the video | excellent motion (1.7 px after 16 frames) but no better verdict: bees don't move too fast, they hide |
| flight filter | flying bees should not start a stay | speed rule; 0.25 s minimum stay | speed rule finds 0–1 of 3 landings; the minimum stay removes the flight fragments |

### 3.2 Final race (decision 92 rule, decision 93 result)
Slide visuals (design system, German): `reports/slides/race_final.png` (every candidate vs. P1, paired intervals) and `journey_numberline.png` (all attempts on one scale with the two ceilings), from `scripts/36j_tracking_visuals.py`. Explanations of every method: [tracking.md §0](../method/tracking.md) (incl. §0.7 CoTracker3, §0.8 flying bees, the final method in one paragraph).
Every remaining candidate against P1 on the same resampled video (paired block bootstrap). Nothing beats P1; ties go to the simpler pipeline. Table: [tracking.md §1c](../method/tracking.md), `reports/tracking/final_race/summary.md`.

| candidate | lingering F1 | Δ F1 vs P1 [paired 95 %] | headline share error |
|---|---|---|---|
| **P1** | **0.72** | – | **−0.06** |
| P1 + link model | 0.72 | +0.004 [+0.000, +0.014] | −0.05 |
| P1 + identity network (seed 0 / 1) | 0.72 | +0.004 / +0.000 | −0.06 / −0.07 |
| CoTracker3, point owns the identity | 0.72 | +0.002 [−0.045, +0.101] | −0.28 |
| CoTracker3 as motion model | 0.70 | −0.022 [−0.102, −0.005] | −0.16 |
| own centroid tracker + stitching | 0.59 | −0.131 [−0.197, −0.054] | −0.35 |

### 3.3 Baselines for the share (26.11., after the test; descriptive, nothing changed)
| on the clips' hand truth | V1 (val) | T1 (2123) | T3 (2125) | source |
|---|---|---|---|---|
| **naive tracker**: ByteTrack defaults, no stitching, no crowd rule, track end = stay end | share 0.07 vs. true 0.63: **−0.56** [−0.70, −0.40]; F1 0.73; mostly tracked 0.34; 1,005 stays. At τ 4.5 s: **0.18 vs. true 0.92** | not run (not frozen; David decides) | not run | `reports/tracking/naive_baseline/` |
| naive tracker, lost = censored | **+0.02** [−0.14, +0.18] | – | – | same |
| **constant guess 0.50** (no video) | −0.13 | −0.20 | +0.03 (mean abs. 0.12) | computed from the true shares |
| **P1** | −0.06 | −0.24 | +0.14 (mean abs. 0.14) | [test_results.md](test_results.md) |

**Reading:** censoring, not tracking, makes the share right (−0.56 → +0.02 on V1); stitching makes stays whole (mostly tracked 0.34 → 0.44, 1,005 → 372 stays) but leaves the per-stay F1 unchanged on V1. On the level of the share over a 60-s clip, P1 is **not demonstrably better than a constant guess** on three judgment-chosen clips; the pipeline adds what a constant cannot: a per-stay verdict well above chance, dwell distributions and windows over time. Discussion point, not a slide claim of success.

### 3.4 After the test: literature remedies for identity loss, tried on val/train (26.11., decisions 103–107)
Rule fixed before each result; no new clicks, so no fresh test (decision 106). 32 settings, none beats P1: contact cuts + global linking (A1, tie), identity-aware linking over 2–3 s (A2, worse), appearance in the frame-to-frame assignment (A3, tie or worse although same-bee vs. neighbour AUC 0.98), slit end rules (A4/A5, share 0.89–0.97 vs true 0.63). Table: `reports/tracking/attempts_v2/summary.md`. **Reading:** the measured limits are a hidden bee having no detection, and the start/end typing at the slit, to which the share is far more sensitive (0.33–0.97 on the same tracks) than to tracking.

### 3.5 Round 2 after a deep literature search (27.11., decisions 108–110)
Five methods from primary sources ([research report](../research/deep_research/reports/Lost%20bee%20tracks%20under%20occlusion.md)), rules fixed beforehand, val/train only: unambiguous hidden-bee linking (anTraX) ties exactly (only 16 unambiguous 1-in/1-out cases in 33 s of V1), hidden-bee links with identity check and forward/backward disagreement censoring are worse on F1, and the tracking-free share from the count autocorrelation fails its hand check (S(12) 0.09). **Peterson bounds** for the reported share: non-test 2123 0.42 inside a band of 0.16–0.97 if every uncertain end were the opposite; V1 0.58, band 0.28–0.99 around the true 0.63 (`reports/share/counts_estimator/summary.md`).

## 4. From stays to the answer: τ and the share (Method / Results)
| number | value | source |
|---|---|---|
| τ, where passing turns into lingering (two-process fit, censored; passing 1.6 s, 24 %; lingering 72 s, 76 %) | **4.5 s** (fit 4.37 [2.73, 6.94]; sensitivity 0.8–20.3 s) | `reports/survival/…_fr1_40_fp40/summary.md`, [survival.md](../method/survival.md) |
| share of lingering arrivals, whole 2123 recording | **0.77** [0.75, 0.79] (n 3,591, 73 % censored); 5-min windows 0.74–0.83, no trend | `reports/share/…__tau4.5_final_C3/summary.md` |
| share of lingering arrivals, whole 2125 recording | 0.81 [0.75, 0.86] (n 538, 83 % censored) | same |

| where lingering time lies on the board (median depth, 0 = slit edge, 1 = front edge; decision 102; computed with τ 12 s and the earlier typing, not yet recomputed) | 0.49 [0.48, 0.49] (2123, n 4,924), 0.34 [0.34, 0.35] (2125, n 655) | `reports/share/board_paths_final/summary.md` |

**Why τ from data:** the threshold is fitted where the short "passing" and the long "lingering" stay populations cross, instead of being set by hand (regression + threshold, S.74–75).

## 5. Human reference (Results / Discussion)
- Masks: blind re-label of 2 val frames ([models.md](../method/models.md), `reports/detector/human_ceiling/`).
- Stays: **V1b** (blind re-click of V1 0–10 s), scored 27.11. (decision 111): on the same 10 s at τ′ = 5 s, human vs. human mostly tracked **0.86** [0.80, 0.91], verdict F1 **0.95** [0.91, 0.98], start/end error 0.16 / 0.23 s, start/end types 20 of 20 equal; P1 vs. human 0.54 [0.45, 0.62], F1 0.84 [0.77, 0.90], 0.57 / 0.74 s. By how often a bee is hidden (rarely / sometimes / often, n 61 / 43 / 23): human 0.92 / 0.88 / 0.65, P1 **0.79** / 0.33 / 0.26 (stay typing of decision 115; `human_reference_C3.md`); the 18 bees the two hand passes disagree on are hidden in 33 % of their frames (others 9 %). Over 0–30 s (n 58 / 91 / 18): P1 mostly tracked 0.62 / 0.30 / 0.17; verdict F1 at τ 4.5 s 0.92 / 0.85 / 0.67 (matched predictions only). `reports/tracking/human_ceiling/`, slide visual `reports/slides/human_vs_model_C3.png`. V1b is scored on its own 10-s window, not put next to the 30-s F1. It is scored on the same 10 s as P1, at τ′ = 5 s, plus start/end type agreement (decision 103, [evaluation_plan.md](../method/evaluation_plan.md) § Human reference). One person on two days = self-consistency, a lower bound of annotator variability (S.218).

## 6. Test (first run 25.11.2026, decision 98; Level 3 rescored 30.11., decision 115)
T1 = 2123 seq 070–071 (60 s), T3 = 2125 seq 007–008 (unseen setup). Generalisation = the gap between 2123 and 2125, one unseen setup only. The Level-3 rows below were scored with the stay typing of decision 115 **after** the first test, so they are not a blind first test ([test_results.md §0](test_results.md)). Every number with interval, n and source: **[test_results.md](test_results.md)**.

| number | 2123 test | 2125 test | gap / note |
|---|---|---|---|
| detector AP50 (40 frames) | **0.983** [0.972, 0.986] (1,313 bees) | **0.974** [0.960, 0.982] (606 bees) | +0.009 [−0.006, +0.023] |
| baseline AP50 | 0.687 [0.641, 0.739] | 0.303 [0.263, 0.350] | +0.384 [+0.316, +0.449] |
| lingering F1 (T1 / T3) | **0.66** [0.62, 0.70] (288 stays) | **0.76** [0.71, 0.82] (159 stays) | val V1 0.69 |
| share of lingering arrivals, predicted − true | **−0.14** [−0.24, −0.03] (0.78 vs 0.92) | **+0.03** [−0.14, +0.18] (0.78 vs 0.75) | val V1 −0.09; clip noise and setup can't be separated |
| mostly tracked | 0.33 | 0.37 | val V1 0.40 |

**The story in one line:** finding bees transfers to the new setup (the baseline does not); the lingering verdict is well above chance on both test clips; the share on a single 60-s clip is off by up to 14 points (under-estimated in 2123), so window shares carry that error next to their sampling interval.

## 7. Limits (Discussion)
- One 30-s val clip (167 stays); intervals are wide because neighbouring bees share crowds and errors.
- Censoring is high (73 % / 83 % of arrivals), mostly track breaks; Kaplan–Meier assumes the break is independent of the remaining stay, which holds only approximately (long stays break more often). The clip errors measure the result.
- τ depends on the model (0.8–20.3 s across settings; BIC prefers three processes).
- The test clips were rescored after the first test (decision 115). The audit behind it is itself a finding: the first test exposed a systematic error (opposite signs on the two clips), traced on val/train hand clicks to the uncalibrated slit rule; the end-typing rule moves the share more than any tracker change ([test_results.md §0](test_results.md)).
- The tracking limit is hidden bees; no tracker or learned linking recovers them. Next: crowd instance labels for the detector, a `flying` class (only 18 flagged train bees so far), a steeper camera angle.
- 2125 is one unseen setup; no general robustness claim.
