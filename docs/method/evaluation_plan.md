# Evaluation plan (10.11.2026, decisions 46–48; rewritten 26.11.2026, decision 103)

How we measure whether Die Türsteher works. There are three levels, because a benchmark scores a model, not a system (lecture S.44). The core of the project is Level 3: the lingering share the beekeeper sees. Every number is a distribution with a bootstrap CI and its n (S.40–42); subgroups 2123 sunny / 2123 even / 2125 (S.255). Binding rules: § Evaluation protocol below.

**Status 30.11.2026:** Levels 1 and 3 are done; the first test ran 25.11. (decision 98), Level 3 was rescored on 30.11. with the stay typing of decision 115. The numbers are in [results/README.md](../results/README.md) and [test_results.md](../results/test_results.md); this page says how they were measured. The **human reference for stays (V1b)** was scored on 27.11. (decision 111; `reports/tracking/human_ceiling/`). Its scoring had been rewritten on 26.11. because the old plan could not work (§ Human reference, decision 103). Nothing here changes a frozen setting or a test number.

## 0. Terms used below: how they work and why (24.11.)
Each with a **Sprechsatz** (German, for the Q&A). Detector terms (IoU, AP50, AP50:95, F1): [models.md §0.1](models.md). Survival terms (Kaplan–Meier, censoring, τ, cluster bootstrap): [survival.md](survival.md).

- **Bootstrap over frames:** draw the 12 val frames 2,000 times *with replacement* (within each light phase), recompute AP/F1 on each draw; the middle 95 % is the interval. Frames, not bees, are the unit because bees in one frame share light and crowding. **Paired bootstrap:** both models are scored on the *same* drawn frames and the difference is taken per draw; this cancels "hard frames" and is far more sensitive than comparing two separate intervals. Why not an analytic interval: AP has no simple variance formula. Details and the cluster bootstrap over sequences: [survival.md §6](survival.md).
  > **Sprechsatz:** Wir ziehen die Val-Bilder 2.000-mal mit Zurücklegen neu und rechnen jedes Mal AP aus; die mittleren 95 % sind das Intervall. Modelle vergleichen wir auf denselben gezogenen Bildern, so fallen schwere Bilder aus der Differenz heraus.
- **COCO matching with ignore regions (`pycocotools`):** predictions are sorted by confidence; each one, from the most confident down, takes the unmatched hand-labelled bee it overlaps most (mask IoU ≥ 0.5) → true positive; no partner → false positive; bees never taken → missed. A prediction that lies in a `bee_crowd` or `unsure` region (`iscrowd`) is neither right nor wrong (rules 13, decision 41): there the truth is unknown, so the model is neither rewarded nor punished. Precision–recall over all confidence thresholds → AP. **Operating point** = the confidence with the best F1 on val; frozen and reused on test (`--conf`), because choosing it on test would tune on test.
  > **Sprechsatz:** Jede Vorhersage, von der sichersten abwärts, darf sich eine Handlabel-Biene mit mindestens 50 % Überlappung nehmen; in Trauben wird weder belohnt noch bestraft, weil dort auch wir die Wahrheit nicht kennen.
- **Mostly tracked / mostly lost, tIoU, spatial gate (Level 2–3):** a hand-clicked stay is matched to the predicted stay that starts and ends within the **spatial gate** (40 px ≈ one bee length: closer than the neighbouring bee, wider than the 0.25-s lag of a hand click) and overlaps it most in time; **temporal IoU** = shared seconds / seconds covered by either. tIoU ≥ 0.1 only *finds* the counterpart (a fragmented prediction still gets matched, so we can see how fragmented it is); the quality is judged by **coverage**: ≥ 80 % of the clicked interval = mostly tracked, < 20 % = mostly lost (MOT16 convention, Li et al. 2009; the thresholds are the published ones, not tuned), plus tIoU ≥ 0.5 = not over-merged (the prediction is not twice as long because it swallowed a second bee).
  > **Sprechsatz:** Eine Biene gilt als „mostly tracked“, wenn ein einziger vorhergesagter Aufenthalt mindestens 80 % ihres geklickten Aufenthalts abdeckt und nicht doppelt so lang ist – 80 % ist die Standardschwelle aus der Tracking-Literatur.
- **HOTA, IDF1, MOTA (why not):** all three compare identities **frame by frame**: MOTA counts misses, false alarms and ID switches per frame; IDF1 is the F1 of "the right ID on the right object" over all frames (Ristani et al. 2016); HOTA balances detection and association accuracy (Luiten et al. 2021). They need the position of every bee in every frame; our ground truth is clicked stays (start, end, a path point every 10 frames), so they cannot be computed (decision 79). A hybrid version is a diagnostic only (Level 2 below).
  > **Sprechsatz:** HOTA und IDF1 brauchen die Position jeder Biene in jedem Bild – das wären bei uns Zehntausende Klicks. Wir messen deshalb auf Ebene der Aufenthalte, mit der Standardgröße „mostly tracked“.
- **Bee-size scaling (`--bee-scale`, 2125):** in 2125 the camera is closer, a bee is ~60 px long instead of ~40 px (`config/roi.json`). Every pixel setting that means "about one bee" (stitching 20 px, crowd radius 40 px, scorer gate 40 px, baseline sizes) is converted from bee lengths with the factor 1.5 (areas × 2.25), so the rules mean the same thing in both setups. **Why not resize the 2125 frames instead:** the detector would then see bees at a size it was trained for, but blurred by the down-scaling and with a different crop: the detector would no longer run unchanged on raw video, and that is exactly the generalisation we want to measure. Scaling settings keeps the input untouched and changes only our hand-set rules. (Note: decision 52 named the policy ratio 20 : 15 ≈ 1.33 for the baseline; decision 88 (4) and the scripts use 1.5 from the measured bee length; 1.5 is what runs.)
  > **Sprechsatz:** In 2125 sind Bienen 1,5-mal so groß; alle Regeln, die „eine Bienenlänge“ meinen, rechnen wir deshalb in Bienenlängen um, statt die Bilder zu verkleinern – so läuft der Detektor unverändert auf dem Rohvideo.

## Level 1 – detector (frames, Phase 3–4) ✅
- **Headline: mask AP50** (area under the precision–recall curve at IoU 0.5, S.263–264), COCO scoring with pycocotools; `bee_crowd` and `unsure` are ignore regions (decision 41). Why AP50: from each mask the pipeline needs only the centroid (the tracker uses box and confidence), and at ~40 px per bee AP50:95 mostly measures 1–2 px of outline wobble and label noise. **AP50:95** is the secondary, COCO-comparable number (decision 46).
- At the operating threshold chosen on val: precision, recall, F1; count error per frame (bees with centroid in the ROI, median and max).
- **CIs:** bootstrap over frames within each subgroup (recompute pooled AP, don't average per-frame AP); by-sequence bootstrap as a sensitivity check. Comparisons: paired bootstrap of the difference; ≥ 2 seeds, no claim smaller than the seed spread (S.44).
- **Next to every result:** the non-learning baseline (S.30) and the human ceiling (§ Human reference). Baseline: `scripts/23_baseline.py`, two variants (val AP50 on the v1.2 labels: naive 0.010, tuned 0.642 [0.583, 0.701]); design, variants, failure analysis and limits in [reports/detector/baseline/baseline_design.md](../../reports/detector/baseline/baseline_design.md) (decision 51). It uses 60 video frames and cannot see bees that sit still, so it is a bar for "found the bee", not for long stays. At the one-time test it also ran on the 2125 frames with its pixel sizes converted by the bee length of `config/roi.json` (`--bee-scale`, decision 88; nothing tuned on 2125), so the 2123 → 2125 gap is reported for the baseline and the detector.
- **What Level 1 does not measure:** bees inside crowd regions are ignored, so AP50 0.98 is about bees a human can separate. On the test frames 533 detector detections fell into ignore regions and counted neither way. Crowds are where tracking loses bees ([tracking_failures.md](../results/tracking_failures.md)), so "finding works" means finding separable bees, not bees under bees.
- **Implemented in `scripts/22_eval_masks.py`** (decision 49; usage and rules in its docstring): up to 1,000 detections per frame, AP checked against pycocotools on every run, operating point = best-F1 confidence on val (`--conf` on test), 2,000-resample bootstrap over frames within each light phase (+ sequences as sensitivity), test refused without `--final-test` and logged. Predictions in `data/predictions/` (from `scripts/24_predict.py`, decision 53); scores in `reports/detector/<model>/eval/`, run log in `reports/detector/runs.csv`.

## Crowds in tracking (implemented, decisions 64 and 83)
The detector has no crowd class (decision 56), so crowds are found by a rule: an open track end or start with ≥ 2 other detections within 40 px (one bee length; ×1.5 in 2125) is `into_crowd` / `from_crowd`. A bee that disappears into a crowd is not "gone": its stay is **right-censored** ("≥ t"). A bee that comes out of a crowd has an unknown start and is left out of the Kaplan–Meier curve and the τ fit (D4). P1 joins two pieces only when one ends and the next starts within 1 s and 20 px, never across the slit ([tracking.md](tracking.md)). Anything less certain stays split and censored: inside a crowd even a human cannot tell which bee left, so censoring is the honest answer and survival analysis handles it. A track lost on the open board (`lost`) is censored as well (D5, decision 83); "lost = ended" is the reported sensitivity.

## Level 2 – tracking on the stay interval (Phase 4; decision 79) ✅
- **HOTA, IDF1, MOTA are not computable:** they need ground truth in every frame (Luiten et al. 2021: "a set of detections in each frame"; Ristani et al. 2016; Bernardin & Stiefelhagen 2008). Our ground truth is hand-clicked stays (start, end, path points), so these metrics are left out, and the slide says why.
- **Used instead (closest published practice for sparse ground truth):** *mostly tracked* = share of hand stays whose matched prediction covers ≥ 80 % of the hand interval, *mostly lost* < 20 % (MT/ML, Li et al. 2009 / MOT16); fragmentation = predicted stays per hand stay; |start| and |end| error in s (median, p90) where the hand start/end is observed. Rodriguez et al. 2021 (hive entrance, 79 hand tracks) report MT, fragmentations and ID switches the same way. Implemented in `scripts/36_eval_stays.py`.
- **Zone diagnosis (decision 78):** the same numbers split by where the hand stay ended (slit band, front edge, image side, open board), to show where the tracker loses bees. A diagnosis, not a tuning target.
- **Hybrid HOTA/IDF1 (decision 79):** not built. It would have been a diagnostic of association only (detection perfect by construction, missed bees missing from its ground truth, S.46). The stay-level numbers above answer the same question for the slides.

## Level 3 – the system output (stays and lingering, Phase 4–5): headline of the project ✅
Ground truth = a **stay log** per clip, clicked by hand with `scripts/30_stay_clicker.py` under [stay protocol v1](stay_protocol_v1.md) (no model pre-labels, S.46): per stay start/end frame and point, path points, start and end type, censoring.
- **Matching:** spatial gate (40 px ≈ one bee length at the predicted start and end, measured along the hand path) + Hungarian matching on temporal IoU (match if tIoU ≥ 0.1; also reported with tIoU ≥ 0.5). Click lag 15 frames and bee scale are on, as at the test (decision 83).
- **Scored window (decision 78):** V1 0–30 s, test clips 60 s. Stays starting later are dropped. Stays still running at the window end are cut there and right-censored, for hand clicks and predictions alike.
- **(a) Dwell time per stay:** error = predicted − true duration on fully observed stays; median and p10/p90 of absolute and relative error (S.40–41); MAE and bias (mean signed error) as supplementary numbers (decision 76). Only hand rows with `status = done` are scored; open marks are counted.
- **(b) Lingering verdict = binary classification of stays, positive class = lingering (S.263):** precision, recall, F1 at τ = 4.5 s (decision 115; 12 s until 30.11., decision 88); PR curve with the predicted duration as score (AP, plus prevalence = AP of chance, S.255); F1 over a τ range as sensitivity. Censored hand stays shorter than τ are undecidable: excluded and counted. τ has no ground truth, so this measures the pipeline, not τ.
- **(c) Beekeeper number (headline, decision 89):** **Kaplan–Meier S(τ) on arrivals** (stays with an observed start) longer than 0.25 s, lost = censored, predicted vs. true; error = predicted − true, with n arrivals on each side. Sensitivities: all arrivals, lost = ended, all-stays Kaplan–Meier (biased upward), naive count. CI: cluster bootstrap over stays (one clip each, so optimistic; say so).
- **What the share comparison compares:** the hand clicks and the pipeline define "arrival" and "observed end" differently. A human sees whether a bee went into the hive or into a crowd; the pipeline decides by position. Since decision 115 an end counts as observed only in the slit band (1.5 bee lengths), the front-edge band (1 bee length) or at the board line, and a break with a new piece within 1 s and 1 bee length is censored and starts no arrival ([tracking.md §0.5](tracking.md)). The numbers that follow describe the earlier typing (25-px slit strip), as scored on 26.11.: The pipeline also starts a new arrival (`appeared`) when a broken track restarts on the open board. On V1 (val, 0–30 s): 55 hand arrivals vs. 82 predicted (41 of them `appeared`); 56 of 79 observed hand ends vs. 88 of 92 observed predicted ends are "into the hive". So the predicted share rests almost entirely on track ends at the slit, the most crowded place on the board. This is a likely reason for the −0.24 on T1, the most crowded clip, but it is not tested. It is a Discussion point and not a fix: the pipeline is frozen (decision 98).
- **(d) Kaplan–Meier curves** predicted vs. true (arrivals), difference in median and restricted mean dwell time up to 30 s.
- **Baseline at Level 3 (S.30; 26.11., V1 only, descriptive):** ByteTrack defaults, no stitching, no crowd rule, track end = stay end: share −0.56 [−0.70, −0.40]; the same tracker with lost = censored: +0.02 (`reports/tracking/naive_baseline/`). A constant guess of 0.50 is the second baseline ([results/README.md §3.3](../results/README.md)).
- **Implemented:** `scripts/36_eval_stays.py` (scorer), `scripts/40_survival.py` (τ fit, Kaplan–Meier, restricted mean; maths in `src/tuersteher/survival.py`), `scripts/50_share.py` (share per 5-min window), `scripts/36g_final_test.py` (the one-time test, all settings frozen with sha256).

## Ground truth and n
- **Stay clips** (decision 78, `config/gt_clips_v2.json`; v1 = decision 69): test **T1** 2123 seq 070–071 (60 s, even) and **T3** 2125 seq 007–008 (60 s), the clips of decision 21; val **V1** 2123 seq 063–065 scored on 0–30 s; blind second pass **V1b** = V1 seconds 0–10. V2 and T2 (sunny) were dropped for time, so the sunny subgroup is covered at Level 1 (frames) only. Effort: on average ~2.2 min of clicking per clip second (526 min for 240 s of clips; `reports/dataset/facts/facts.md`).
- **All three scored clips are judgment samples** (S.180–184): T1 was picked because many cells were occupied ≥ 30 s, so lingering is over-represented; V1 is a crowded even-light block. Say this on the slide. Only the V1b window was drawn at random (seed 20261116).
- **V1 (val)** was the only place to set re-linking, the crowd rule and the D5 variant, and to debug Level 3. Everything in the tracker race (decisions 92–93) was chosen on these 167 stays, so the V1 numbers are optimistic (selection on one clip). T1 and T3 are the honest numbers; V1 is context.
- τ is fitted on predicted stays of the 2123 sequences outside the test blocks and applied unchanged to 2125 (decision 48). It was first fitted before the test (12 s) and refitted after the test with the stay typing of decision 115 (4.5 s), without test data; the test clips were then rescored (labelled as such).

## Human reference (annotator variability, S.206–212, MUST)
### Frames (done 11.11.)
F1 0.968, mask IoU median 0.91 (detector v1 on the same frames 0.962). 2 val frames re-labelled blind (`data/labelling/selfcheck/`, picked at random on 10.11., one per light phase, seed 20261110) and scored against the first labels with the Level-1 pipeline: P/R/F1 at IoU 0.5, matched-IoU distribution, count difference. Run: `.venv/bin/python scripts/22_eval_masks.py --pred data/labelling/selfcheck --name human_ceiling_selfcheck --out reports/detector/human_ceiling/eval`. Hand labels have no confidence scores, so there is no AP. Where the second labelling says `bee_crowd` or `unsure`, first-labelling bees lying ≥ 50 % inside are ignored and counted, as for the first labelling's regions (decision 50).

### Stays: V1b (rewritten 26.11.2026, decision 103)
**What V1b is:** David clicks V1 seconds 0–10 a second time, blind and on another day, with no V1 clicks and no model output shown. The window was drawn at random from the three 10-s windows of 0–30 s (seed 20261116). The clicker stops at the end of the window (decision 79), so every V1b stay is cut at 10 s.

**Why the old plan does not work:** it said "scored with the Level-3 metrics" and planned to put the result next to P1's lingering F1 of 0.72 (τ 12 s, 0–30 s). In a 10-s window, no stay can be seen for longer than 12 s. So at τ 12 s no stay is lingering in either pass: the F1 has no positives, and the Kaplan–Meier S(12 s) does not exist beyond the last time seen (10 s). And 0.72 was measured on 30 s, with other bees and many stays seen for longer. A human number from V1b cannot be put next to 0.72.

**What is scored instead:** two comparisons on the **same window** (V1 0–10 s), with the **same settings**, both against pass 1 (V1) as the reference:
- **(H) human vs. human:** V1b against V1.
- **(M) model vs. human:** the frozen P1 stays of V1 against V1, cut to the same 10 s.

| number | why | note |
|---|---|---|
| stays per pass, matched share, share with tIoU ≥ 0.5, mostly tracked, fragmentation | do the two passes see the same bees with the same intervals? | n per pass stated |
| \|start\| and \|end\| error (median, p90) where both ends are observed | how precisely a human places a start or end | the frame-level ceiling for timing |
| dwell error on stays fully observed in both | duration agreement | small n; report n |
| **F1 of "stay longer than τ′" at τ′ = 5 s** (primary), 2 s and 8 s (sensitivity); positive class = longer than τ′ | the verdict agreement that a 10-s window can measure | τ′ fixed here, before scoring; 5 s stays well inside the 10-s window; at 8 s only stays seen almost the whole window are decidable |
| **start and end type agreement** on matched pairs (confusion table: `entered_hive` / `into_crowd` / `walked_off_front` / `flew_off` / `lost` / `clip_end`; starts likewise) | how reliably a human tells "into the hive" from "into a crowd" at the slit; the predicted share depends on exactly this label (§ Level 3) | needs a scorer change, below |

Not scored: Kaplan–Meier S(12 s) and F1 at 12 s (no stay reaches 12 s). The share at τ′ 5 s is printed but not reported: with ~80 stays and a 10-s cut it rests on very few observed ends.

**How to read it:**
- The human F1 at 5 s is the yardstick for **P1's F1 at 5 s on the same 10 s**, not for the 0.72. The slide may say: "on the same 10 s, at 5 s: human vs. human X, model vs. human Y". It may not put a human mark in the 0.72 row.
- A difference between P1 and the human that is smaller than the human disagreement is not claimed (S.218).
- One person on two days measures **self-consistency**, a lower bound of annotator variability; a second annotator would disagree more. Say so.
- Intervals: cluster bootstrap over stays (2,000 resamples), optimistic for one 10-s window; n always stated.

**Runs (after V1b is marked done; numbers only go to `reports/tracking/human_ceiling/`):**
```
.venv/bin/python scripts/36_eval_stays.py --clip V1 --pred data/ground_truth/stays_V1b_rec2123_seq063-065_pass2.csv \
    --eval-until-s 10 --tau 5 --taus 2 5 8 --click-lag 15 --bee-scale \
    --out reports/tracking/human_ceiling --name V1b_vs_V1_0-10s
.venv/bin/python scripts/36_eval_stays.py --clip V1 \
    --pred data/tracks/V1_rec2123_seq063-065/y26s_l12_n40_s0__bytetrack_b1s__P1/stays__f0.25_g1_d20_k2_cd40_nc0.25_h25_b15_G_o0_v0_hv0_bs.csv \
    --eval-until-s 10 --tau 5 --taus 2 5 8 --click-lag 15 --bee-scale --pred-min-s 0.25 \
    --out reports/tracking/human_ceiling --name P1_vs_V1_0-10s
```
The P1 file is the one scored in the final race (`reports/tracking/final_race/P1.json`, field `pred`). Click lag 15 applies to both hand passes alike.

**Scorer change needed for the type table:** `read_pred` in `scripts/36_eval_stays.py` keeps only times, end points and censoring when `--pred` is a second hand-click file, and drops `start_type` / `end_type`. Keeping both fields and adding a confusion table to the report (for hand-vs-hand and model-vs-hand) touches only scoring, not the frozen pipeline. Check with `--self-test` and by re-scoring V1 byte-identical with `reports/test/V1__primary.json`.

## Order of work
1. Level-1 scorer (ignore regions, bootstrap, subgroups) ✅
2. blind re-label of the 2 val frames ✅
3. baseline + detector, Level 1 ✅
4. stay clicker + Level-3 scorer ✅
5. val clip V1 ✅
6. test clips T1, T3 ✅
7. freeze and the one-time test ✅ (25.11., decision 98)
8. blind second pass V1b (10 s) and the two runs above ✅ (27.11., decision 111); the type table is built outside the frozen scorer by `scripts/36o_human_reference.py`

## Slides (S.16)
| Slide | Numbers |
|---|---|
| Method | pipeline, three-level evaluation, human reference, n per level, label effort (masks: round 1 by hand ~5 min/frame, round-2 correction not timed; stays: 873 bees, ~8.8 h of clicking) |
| Results & Discussion | AP50 with CI (2123 vs. 2125, baseline, human ceiling on frames); lingering F1 + PR-AP (test first, V1 as context); share error with CI and n; Kaplan–Meier overlay; human vs. model at τ′ 5 s on V1 0–10 s (only once V1b is scored); limitations: n, judgment-chosen clips, V1 used for every choice, crowds at the slit, one unseen setup |

Sources: Luiten et al. 2021 (HOTA) https://doi.org/10.1007/s11263-020-01375-2 · Ristani et al. 2016 (IDF1) https://arxiv.org/abs/1609.01775 · Bland & Altman 1986 https://doi.org/10.1016/S0140-6736(86)90837-8 · Saito & Rehmsmeier 2015 (PR vs ROC) https://doi.org/10.1371/journal.pone.0118432 · Royston & Parmar 2013 (RMST) https://doi.org/10.1186/1471-2288-13-152 · Brown, Cai & DasGupta 2001 (binomial CIs) https://doi.org/10.1214/ss/1009213286 · COCO eval https://cocodataset.org/#detection-eval · Li, Huang & Nevatia 2009 (MT/ML) https://doi.org/10.1109/CVPR.2009.5206735 · Milan et al. 2016 (MOT16) https://arxiv.org/abs/1603.00831 · Rodriguez et al. 2021 (bee entrance tracking) https://doi.org/10.3389/fcomp.2021.769338 · Bernardin & Stiefelhagen 2008 (CLEAR MOT) https://doi.org/10.1155/2008/246309 · Sledevič et al. 2025 https://doi.org/10.1371/journal.pone.0318401

## Evaluation protocol (binding for the whole project)
- **2125 never drives a decision:** model selection, early stopping and all settings come only from the 2123 validation set.
- **The test set is evaluated once,** at the end of Phase 4 (`src/tuersteher/testgate.py` logs every access; the one-time test ran 25.11.2026, decision 98).
- **Generalisation result = gap between the 2123 test and the 2125 test.** It covers one unseen setup only, so no general robustness claim.
- **Allowed:** running the finished model on 2125 in Phase 5 to measure stay durations: that is using the model, not training or tuning it.
- **Scores always carry confidence intervals** from a bootstrap over frames (or over bees/stays where stated), with n.
- **Val/test labels by hand only:** no model pre-labels and no external data in val/test (lecture S.46).
