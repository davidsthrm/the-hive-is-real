# One-time test – results sheet (25.11.2026)

Every number of the one-time test with its 95 % interval, n and source file: the sheet the slides are filled from. The test ran once (`scripts/36g_final_test.py --run`, RUN START 20:49:30, RUN END 21:15:13 on 25.11.2026, `reports/phase4/test_access.log`), on the settings frozen at commit `2c62c3d` (`reports/phase4/freeze/freeze_manifest.json`, freeze commit `1c6d6a9`): detector v1 `y26s_l12_n40_s0`, tracker P1 (decision 93), τ = 12 s (decision 88), predicted stays > 0.25 s, T1 scored over 60 s, scorer gate 40 px, tIoU 0.1, click lag 15, bee scale, lost = censored (decision 83). Nothing was tuned after the freeze. Overview: [README.md](README.md) (results tracker); visuals: `scripts/36k_test_visuals.py`.

How to read: value [95 % interval] (n). Positive class for precision/recall/F1 at Level 3 = **lingering** (stay longer than τ). T1 = 2123 seq 070–071 (test block, 60 s), T3 = 2125 seq 007–008 (unseen setup, 60 s), V1 = 2123 seq 063–065 (val, 30 s; scored side by side with the same frozen settings). Generalisation = the gap between 2123 and 2125: **one unseen setup only, never a claim of general robustness.**

## 1. Level 1 – finding bees on the 40 test frames
Labels v1.2 by hand; operating confidence from val (detector 0.559, baseline 0.179; [what that is](../method/models.md)); intervals: bootstrap over frames inside each light phase, 2,000 resamples; sequence resampling as a sensitivity. Source: `reports/models/yolo26/eval/final_test/y26s_l12_n40_s0_test.{md,json}`, `reports/models/baseline/eval/final_test/baseline_l12_test.{md,json}`.

| subgroup | frames (seq) | bees | detector AP50 | detector F1 (P / R) | baseline AP50 | baseline F1 |
|---|---|---|---|---|---|---|
| 2123 all | 20 (10) | 1,313 | **0.983** [0.972, 0.986] | **0.962** [0.953, 0.971] (0.954 / 0.971) | 0.687 [0.641, 0.739] | 0.789 [0.761, 0.817] |
| 2123 sunny | 10 (5) | 593 | 0.985 [0.982, 0.991] | 0.968 [0.962, 0.973] | 0.695 [0.643, 0.752] | 0.791 [0.757, 0.821] |
| 2123 even | 10 (5) | 720 | 0.974 [0.961, 0.988] | 0.958 [0.941, 0.973] | 0.683 [0.608, 0.762] | 0.788 [0.742, 0.829] |
| 2125 | 20 (20) | 606 | **0.974** [0.960, 0.982] | **0.928** [0.912, 0.942] (0.915 / 0.941) | 0.303 [0.263, 0.350] | 0.540 [0.497, 0.580] |
| val (Phase 3, for comparison) | 12 | 740 | 0.984 [0.980, 0.989] | 0.957 | 0.642 | 0.766 |

- **Gap 2123 − 2125:** detector AP50 **+0.009 [−0.006, +0.023]** (sequences resampled [−0.005, +0.023]), F1 +0.035 [+0.018, +0.053]; baseline AP50 **+0.384 [+0.316, +0.449]**, F1 +0.250 [+0.199, +0.300]. The learned detector loses about 3 F1 points on the new setup; the hand-set baseline (its pixel sizes converted by the bee length, nothing tuned on 2125, decision 88) loses about half its AP50.
- **AP50:95** (mask outline): detector 0.641 [0.628, 0.655] on 2123, 0.601 [0.580, 0.623] on 2125; baseline 0.267 / 0.094.
- **Val vs. test 2123:** AP50 0.984 → 0.983, F1 0.957 → 0.962: the detector chosen on val holds on the 2123 test frames.
- **Bees on the board per frame** (count error predicted − labelled, median): 2123 +1.0 [+0.0, +3.0] (median 66 bees), 2125 +0.5 [+0.0, +3.0] (median 30 bees); largest absolute error 12 (2123) and 3 (2125).
- **Mask IoU of right detections**, median (p10): 2123 0.84 (0.73), 2125 0.83 (0.69).
- Ignore regions (crowd, unsure): 533 detector and 343 baseline detections there count neither way.

## 2. Level 3 – stays and the share of lingering bees on the hand-clicked clips
Source: `reports/phase4/test/summary.md` and `reports/phase4/test/<clip>__<variant>.json` (`scripts/36_eval_stays.py`). Intervals: cluster bootstrap over stays, 2,000 resamples, one clip each: **optimistic** (neighbouring bees share crowds; the block bootstrap of the race gave wider intervals on V1). n true / predicted = arrivals (stays with an observed start, > 0.25 s) that enter the share.

### 2.1 Headline: share of lingering arrivals (Kaplan–Meier S(τ), lost = censored; decision 89)
| clip | hand-clicked | predicted | **error predicted − true** | n true / pred |
|---|---|---|---|---|
| V1 (val, 2123, 30 s) | 0.63 [0.48, 0.77] | 0.57 [0.44, 0.71] | **−0.06** [−0.25, 0.15] | 55 / 84 |
| T1 (test, 2123, 60 s) | 0.70 [0.59, 0.81] | 0.46 [0.36, 0.56] | **−0.24** [−0.38, −0.09] | 86 / 198 |
| T3 (test, 2125, 60 s) | 0.47 [0.33, 0.61] | 0.61 [0.43, 0.79] | **+0.14** [−0.09, 0.37] | 60 / 74 |

- On T1 the pipeline **underestimates** the share of lingering arrivals by 24 points; the interval excludes 0. The val error (−0.06) did not carry over to the 2123 test clip.
- On T3 (new setup) it **overestimates** by 14 points; the interval includes 0.
- The two errors have opposite signs, so the 2123-vs-2125 "gap" of the share (+0.38 between the two errors) mixes clip-to-clip noise with the setup change; with one clip per recording the two cannot be separated. What can be said: **on a single 60-s clip the share is off by up to about a quarter**, in either direction.
- **This is not a check of a 5-min window:** the hand truth is a 60-s clip (30 s for V1); the per-window shares of whole recordings (§4) are never compared with hand clicks. The clip error is the best available estimate of the estimator's error, not a measured window error.

### 2.2 Lingering verdict per stay and tracking
| clip | lingering F1 | P | R | AP (chance) | mostly tracked | mostly lost | GT stays (start-censored) | pred stays |
|---|---|---|---|---|---|---|---|---|
| V1 | **0.72** [0.64, 0.79] | 0.77 [0.67, 0.85] | 0.68 [0.58, 0.77] | 0.75 (0.29) | 0.44 | 0.16 | 167 (112) | 372 |
| T1 | **0.58** [0.51, 0.64] | 0.58 [0.51, 0.66] | 0.58 [0.50, 0.65] | 0.56 (0.27) | 0.30 | 0.18 | 288 (202) | 684 |
| T3 | **0.65** [0.55, 0.73] | 0.68 [0.56, 0.78] | 0.62 [0.51, 0.73] | 0.68 (0.23) | 0.36 | 0.13 | 159 (99) | 377 |

- Positive class = lingering; chance AP = share of lingering GT stays among the decidable ones. Undecidable stays (too short a view to tell, e.g. start- and end-censored below τ): V1 58, T1 110, T3 52.
- "Mostly tracked" = one predicted stay covers ≥ 80 % of the hand stay with tIoU ≥ 0.5; "mostly lost" < 20 %.
- Dwell time on fully observed stays, |error| median: V1 2.0 s [0.7, 2.7] (n 15), T1 3.4 s [1.1, 6.9] (n 29), T3 0.8 s [0.3, 3.7] (n 30); mean signed bias V1 +0.1 s, T1 −3.4 s, T3 −2.7 s (predicted stays shorter: broken tracks).
- F1 over τ (sensitivity, same stays): T1 0.63 / 0.64 / 0.59 / 0.57 / 0.54 at 2 / 5 / 10 / 12.5 / 15 s; T3 0.60 / 0.66 / 0.67 / 0.63 / 0.62.
- T1 is the most crowded clip (288 stays in 60 s, 70 % start in a crowd or at the clip start); its mostly-tracked rate (0.30) is the lowest, and the share error follows it. Why exactly is not tested; the measured tracking limit is hidden bees ([tracking.md](../method/tracking.md)).

### 2.3 Variants (same stays, decision 83)
| clip | variant | share error | F1 |
|---|---|---|---|
| T1 | no click lag | −0.24 [−0.37, −0.10] | 0.57 [0.50, 0.63] |
| T1 | lost = ended | −0.30 [−0.45, −0.16] | 0.58 [0.51, 0.64] |
| T3 | no click lag | +0.14 [−0.08, 0.35] | 0.65 [0.56, 0.73] |
| T3 | lost = ended | −0.00 [−0.20, 0.20] | 0.65 [0.55, 0.73] |
| T3 | **no bee scale** (stays and scorer in raw 2123 pixels) | **+0.46** [+0.33, +0.61] (n pred 231) | 0.64 [0.54, 0.72] |
| V1 | no click lag / lost = ended | −0.06 / −0.17 | 0.72 / 0.72 |

- Click lag: no effect on the share or F1 (< 0.01); it only moves the end of hand stays.
- Lost = ended pushes the share down, as expected (decision 89 (4)); on T3 it happens to land on 0, on T1 and V1 it is worse. Primary stays censored: chosen on val, not switched after seeing the test.
- **Bee scale is essential in a new setup:** without converting the pixel settings by the bee length, T3 has 231 instead of 74 predicted arrivals and the share error grows to +0.46.
- All-stays Kaplan–Meier (comparison only, biased upward): V1 +0.01, T1 −0.07 [−0.13, −0.02], T3 +0.14 [+0.05, +0.23].

## 3. What the test says (for the Results and Discussion slides)
1. **Finding bees transfers:** detector AP50 0.98 on 2123 and 0.97 on 2125 (gap +0.009 [−0.006, +0.023]); the non-learning baseline drops from 0.69 to 0.30. Learning pays off most where the setup changes (S.29–30).
2. **The lingering verdict per bee is right in about 6 of 10 cases** on test (F1 0.58 on 2123, 0.65 on 2125, chance about 0.25), lower than on val (0.72): V1 was the clip every tracking choice was tuned on.
3. **The share is the weak link:** −0.24 on the 2123 test clip, +0.14 on the 2125 clip; a single clip is not enough to tell the sign of the bias. Per-window shares of whole recordings (§4) therefore carry an estimator error of the order of ±0.25 on top of their sampling interval; trends within a recording are more robust than levels (the same pipeline errs in the same way within one setup — an assumption, not tested).
4. Limits: one 60-s test clip per recording; cluster-bootstrap intervals over stays are optimistic; one unseen setup.

## 4. Whole recordings: share per 5-min window and per recording (step 7, filled after the run)
*Pending:* `scripts/50_share.py --final-test --visuals` on 2123 seq 15–89 and 2125 seq 0–20 (frozen settings), and `scripts/40_survival.py` in the frozen-τ mode (Kaplan–Meier, median, restricted mean L = 30 s, share (a) per recording).

## 5. Files
| what | file |
|---|---|
| freeze manifest, access log | `reports/phase4/freeze/freeze_manifest.json`, `reports/phase4/test_access.log` |
| Level 1 | `reports/models/yolo26/eval/final_test/`, `reports/models/baseline/eval/final_test/` |
| Level 3 | `reports/phase4/test/summary.md`, `reports/phase4/test/<clip>__<variant>.json` |
| visuals (local PNG) | `reports/phase4/visuals/test_level1.png`, `test_share.png` (slide style); `reports/phase4/test/test_overview.png` (report style) |
