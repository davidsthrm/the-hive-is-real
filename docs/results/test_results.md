# Test – results sheet (25.11.2026; Level 3 rescored 30.11.2026)

Every number of the one-time test with its 95 % interval, n and source file: the sheet the slides are filled from. The test ran once (`scripts/36g_final_test.py --run`, RUN START 20:49:30, RUN END 21:15:13 on 25.11.2026, `reports/test/test_access.log`), on the settings frozen at commit `2c62c3d` (`reports/test/freeze/freeze_manifest.json`, freeze commit `1c6d6a9`): detector v1 `y26s_l12_n40_s0`, tracker P1 (decision 93), τ = 12 s (decision 88), predicted stays > 0.25 s, T1 scored over 60 s, scorer gate 40 px, tIoU 0.1, click lag 15, bee scale, lost = censored (decision 83). Nothing was tuned after the freeze. Overview: [README.md](README.md) (results tracker); visuals: `scripts/36k_test_visuals.py`.

How to read: value [95 % interval] (n). Positive class for precision/recall/F1 at Level 3 = **lingering** (stay longer than τ). T1 = 2123 seq 070–071 (test block, 60 s), T3 = 2125 seq 007–008 (unseen setup, 60 s), V1 = 2123 seq 063–065 (val, 30 s; scored side by side with the same frozen settings). Generalisation = the gap between 2123 and 2125: **one unseen setup only, never a claim of general robustness.**

## 0. Current numbers (stay typing of decision 115, rescored 30.11.2026)

**What happened.** The first test ran on 25.11. with the frozen pipeline (§1–§4 below are its record).

On 30.11. an audit of the censoring found the cause of a bias (decision 114). The slit strip that typed an end as "entered the hive" was 0.63 bee lengths deep and was never calibrated. Hand-followed bees vanish at a median of 1.07 bee lengths, so the strip counted track breaks as entries.

The stay typing was rebuilt from val and train hand clicks only (decision 115):
- fragment rule: 1 s and 1 bee length
- slit band: 1.5 bee lengths
- front-edge band: 1 bee length

τ was refitted on the non-test 2123 data. The test clips were then **scored again with the finished typing**. These numbers are therefore not a blind first test. Both runs are in `reports/test/test_access.log`.

Detector and tracker are unchanged, so Level 1 (§1) stays as it is.

**Why this matters (a finding, not only a fix):** the first test did its job. Errors in opposite directions on the two test clips (−24 / +14 points) pointed to a systematic error, not noise. The censoring audit traced it to one uncalibrated rule, using val and train hand clicks only. Calibrated on where hand-followed bees really vanish, the rule removes the opposite bias in the two recordings (clip errors −9 / −14 / +3). The lesson for the method: in a censoring-based share, **the rule that decides when an end counts as observed matters more than the tracker** (on the same tracks the share moved from 0.43 to 0.64 at τ 12 s). The price is that the rescored test clips are no longer a blind test, and this sheet says so.

Source: `reports/test/c3_after_test/<clip>__C3_tau4.5.json` (`scripts/50_share.py --final-test --variant C3 --tau 4.5`, through the test gate). τ = 4.5 s. Positive class = lingering. Intervals: bootstrap over stays (the share error: over 3-s blocks).

| clip | lingering F1 [95 %] (P / R) | chance 2p/(1+p) | share hand → model | **share error** [95 %] | arrivals hand / model | mostly tracked |
|---|---|---|---|---|---|---|
| V1 val 2123 (167 stays) | **0.69** [0.62, 0.74] (0.63 / 0.76) | 0.48 | 0.92 → 0.83 | **−0.09** [−0.22, +0.04] | 55 / 64 | 0.40 |
| T1 test 2123 (288) | **0.66** [0.62, 0.70] (0.58 / 0.78) | 0.45 | 0.92 → 0.78 | **−0.14** [−0.24, −0.03] | 86 / 119 | 0.33 |
| T3 test 2125 (159) | **0.76** [0.71, 0.82] (0.68 / 0.87) | 0.40 | 0.75 → 0.78 | **+0.03** [−0.14, +0.18] | 60 / 53 | 0.37 |

**Whole recordings** (`reports/share/…__tau4.5_final_C3/summary.md`):

| recording | share of lingering arrivals [95 %] | arrivals > 0.25 s | censored | per 5-min window |
|---|---|---|---|---|
| 2123 | **0.77** [0.75, 0.79] | 3,591 | 73 % | 0.74–0.83, no trend |
| 2125 | 0.81 [0.75, 0.86] | 538 | 83 % | 0.78, 0.82 |

**Reading:**
- The lingering verdict is well above chance on all three clips.
- In 2123 the share is under-estimated: T1's interval excludes 0.
- On 2125 the share is close to the hand value, but on one 60-s clip only.
- The 2123-vs-2125 gap covers one unseen setup and cannot be separated from clip noise.
- Carrying the val hand share (0.92) to the test clips would be off by 9 points on average, the system by 8. The system adds a verdict per bee, the dwell distribution and windows over time.

## 1. Level 1 – finding bees on the 40 test frames
Labels v1.2 by hand; operating confidence from val (detector 0.559, baseline 0.179; [what that is](../method/models.md)); intervals: bootstrap over frames inside each light phase, 2,000 resamples; sequence resampling as a sensitivity. Source: `reports/detector/yolo26/eval/final_test/y26s_l12_n40_s0_test.{md,json}`, `reports/detector/baseline/eval/final_test/baseline_l12_test.{md,json}`.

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

## 2. Level 3 – first test, 25.11. (earlier slit strip, τ 12 s; superseded by §0)
Source: `reports/test/summary.md` and `reports/test/<clip>__<variant>.json` (`scripts/36_eval_stays.py`). Intervals: cluster bootstrap over stays, 2,000 resamples, one clip each: **optimistic** (neighbouring bees share crowds; the block bootstrap of the race gave wider intervals on V1). n true / predicted = arrivals (stays with an observed start, > 0.25 s) that enter the share.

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

## 3. What the first test said (25.11.; superseded by §0)
1. **Finding bees transfers:** detector AP50 0.98 on 2123 and 0.97 on 2125 (gap +0.009 [−0.006, +0.023]); the non-learning baseline drops from 0.69 to 0.30. Learning pays off most where the setup changes (S.29–30).
2. **The lingering verdict per bee is right in about 6 of 10 cases** on test (F1 0.58 on 2123, 0.65 on 2125, chance about 0.25), lower than on val (0.72): V1 was the clip every tracking choice was tuned on.
3. **The share is the weak link:** −0.24 on the 2123 test clip, +0.14 on the 2125 clip; a single clip is not enough to tell the sign of the bias. Per-window shares of whole recordings (§4) therefore carry an estimator error of the order of ±0.25 on top of their sampling interval; trends within a recording are more robust than levels (the same pipeline errs in the same way within one setup — an assumption, not tested).
4. **Whole recordings (§4):** 2123 0.43 [0.41, 0.45] of 6,512 arrivals lingered (37.5 min, 0.37–0.49 per 5-min window, no trend); 2125 0.72 [0.65, 0.78] of 837 (10.3 min), but 81 % of the 2125 arrivals end censored, so that share depends on the censoring assumption (lost = ended: 0.47). The two recordings are not compared as bee behaviour.
5. Limits: one 60-s test clip per recording; cluster-bootstrap intervals over stays are optimistic; one unseen setup.

## 4. Whole recordings, 25.11. (earlier slit strip, τ 12 s; superseded by §0)
Frozen settings on the whole of 2123 (seq 15–89, 37.5 min, incl. the test blocks) and 2125 (seq 0–20, 10.3 min without the 10-s camera set-up): `32_track.py` / `33_stays.py --final-test`, then `scripts/50_share.py --final-test --visuals` (per window, D6) and `scripts/40_survival.py --final-test` (per recording; τ and t0 from the manifest, **no refit**, decision 48). Share (a) = Kaplan–Meier S(τ = 12 s) on arrivals (observed start) longer than 0.25 s, lost = censored. n lingering = arrivals seen on the board longer than τ (a stay censored before τ enters the share through Kaplan–Meier, not this count). Intervals: cluster bootstrap over sequences (B 1,000 for windows, 500 per recording); **they cover sampling only, not the estimator error of §2.1.** Sources: `reports/share/y26s_l12_n40_s0__bytetrack_b1s__P1__tau12_final/{summary.md,windows.csv,summary.json}`, `reports/survival/y26s_l12_n40_s0__bytetrack_b1s__P1__final/{summary.md,summary.json,km_2123.csv,km_2125.csv}`.

### 4.1 Per recording
| recording | minutes | stays | arrivals > 0.25 s (observed ends) | n lingering | **share (a)** | (a0) all arrivals | (a) lost = ended | median dwell (s) | restricted mean to 30 s (s) | estimator error on the test clip |
|---|---|---|---|---|---|---|---|---|---|---|
| 2123 | 37.5 | 26,823 | 6,512 (2,985) | 1,053 | **0.43** [0.41, 0.45] | 0.38 [0.36, 0.40] | 0.33 [0.32, 0.35] | 7.8 [7.0, 8.8] | 13.7 [13.2, 14.2] | T1 −0.24 [−0.38, −0.09] |
| 2125 | 10.3 | 4,309 | 837 (161) | 156 | **0.72** [0.65, 0.78] | 0.68 [0.62, 0.75] | 0.47 [0.43, 0.52] | 44.3 [28.0, 44.3] | 21.3 [19.5, 22.8] | T3 +0.14 [−0.09, +0.37] |

- 2123 whole (0.43) agrees with the non-test part used for τ (0.42 [0.40, 0.45], 5,511 arrivals): the test blocks add nothing unusual.
- **2125 rests on censoring:** 81 % of its arrivals end censored (into a crowd 47 %, lost 27 %, image border 6 %; 2123: 54 %), only 161 of 837 have an observed end. Kaplan–Meier carries those bees along with the ones still at risk, so the share depends on the censoring assumption much more than in 2123: 0.72 with lost = censored, 0.47 with lost = ended (only `lost` switched; crowd ends stay censored). The 2125 median (44.3 s) sits on a step of few events, so its interval touches the estimate.
- **The gap 2123 vs. 2125 (0.43 vs. 0.72) is not a finding about the bees.** The two recordings differ in setup, crowding and tracking quality as well, and the measured clip errors have opposite signs (2123 −0.24, 2125 +0.14). One unseen setup only.

### 4.2 Per 5-min window (recording clock; a stay belongs to the window it starts in)
| rec | window (min) | seqs | covered (min) | stays | arrivals > 0.25 s | n lingering | **share (a)** [95 %] |
|---|---|---|---|---|---|---|---|
| 2123 | 5–10 | 15–19 | 2.5 (partial) | 1,703 | 379 | 63 | 0.46 [0.40, 0.53] |
| 2123 | 10–15 | 20–29 | 5.0 | 3,326 | 732 | 132 | 0.46 [0.41, 0.52] |
| 2123 | 15–20 | 30–39 | 5.0 | 3,609 | 1,018 | 162 | 0.43 [0.37, 0.48] |
| 2123 | 20–25 | 40–49 | 5.0 | 3,306 | 780 | 162 | 0.49 [0.45, 0.53] |
| 2123 | 25–30 | 50–59 | 5.0 | 4,056 | 1,006 | 127 | 0.37 [0.32, 0.44] |
| 2123 | 30–35 | 60–69 | 5.0 | 3,997 | 882 | 130 | 0.43 [0.38, 0.48] |
| 2123 | 35–40 | 70–79 | 5.0 | 3,454 | 856 | 136 | 0.41 [0.37, 0.46] |
| 2123 | 40–45 | 80–89 | 5.0 | 3,372 | 859 | 141 | 0.41 [0.37, 0.47] |
| 2125 | 0–5 | 0–9 | 4.8 | 2,352 | 412 | 70 | 0.64 [0.57, 0.72] |
| 2125 | 5–10 | 10–19 | 5.0 | 1,775 | 387 | 81 | 0.79 [0.69, 0.89] |
| 2125 | 10–15 | 20 | 0.5 (partial) | 182 | 38 | 5 | 0.78 (one sequence: no interval) |

- 2123: 0.37–0.49 per window over 40 min, no trend; the windows' intervals mostly overlap (the one exception: the neighbouring windows 20–25 min, 0.49 [0.45, 0.53], and 25–30 min, 0.37 [0.32, 0.44]). 2125: two full windows, 0.64 and 0.79.
- **What a window number can and cannot say:** its interval is sampling only; the estimator's error measured on a 60-s clip of the same recording (§2.1) is of the order of ±0.25 and was never measured on a 5-min window. Changes between windows of one recording are read as "no clear change", not as a trend.

### 4.3 Visuals (local PNG, drawn from the numbers above)
Slide style: `reports/slides/share_windows_final.png` (share per window, both recordings, whole-recording share with interval and n), `reports/slides/km_panel_final.png` and `km_panel_top_final.png` (results panel: Kaplan–Meier per recording with τ and censoring ticks; the time axis ends at 30 s, decision 113; whole range: `50_share.py … --km-max-s 0` → `km_panel*_full.png`). Report style: `reports/share/…_final/share_over_time.png` (share (a) and (a0) per window, traffic), `reports/survival/…__final/km_final.png` (Kaplan–Meier with 95 % band per recording).

## 5. Files
| what | file |
|---|---|
| freeze manifest, access log | `reports/test/freeze/freeze_manifest.json`, `reports/test/test_access.log` |
| Level 1 | `reports/detector/yolo26/eval/final_test/`, `reports/detector/baseline/eval/final_test/` |
| Level 3 | `reports/test/summary.md`, `reports/test/<clip>__<variant>.json` |
| visuals (local PNG) | `reports/slides/test_level1.png`, `test_share.png` (slide style); `reports/test/test_overview.png` (report style) |
