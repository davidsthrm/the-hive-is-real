# Evaluation plan (10.11.2026; decisions 46–48)

How we measure whether Die Türsteher works. Three levels, because a benchmark scores a model, not a system (lecture S.44): the essence of the project is Level 3, the lingering share the beekeeper sees. Every number is a distribution with a bootstrap CI and its n (S.40–42); subgroups 2123 sunny / 2123 even / 2125 (S.255). Binding rules: [AGENTS.md](../../AGENTS.md) "Evaluation protocol", [lecture_rules.md](../reference/lecture_rules.md). Items marked **(decide)** are open in [open-questions.md](../open-questions.md).

## Level 1 – detector (frames, Phase 3–4)
- **Headline: mask AP50** (area under the precision–recall curve at IoU 0.5, S.263–264), COCO scoring with pycocotools; `bee_crowd` and `unsure` are ignore regions (decision 41). Why AP50: the pipeline only needs the mask centroid in the ROI; at ~40 px bees, AP50:95 mostly measures 1–2 px outline wobble and label noise. **AP50:95** as the secondary, COCO-comparable number (decision 46).
- At the operating threshold chosen on val: precision, recall, F1; count error per frame (bees with centroid in the ROI, median and max).
- **CIs:** bootstrap over frames within each subgroup (recompute pooled AP, don't average per-frame AP); by-sequence bootstrap as a sensitivity check. Comparisons: paired bootstrap of the difference; ≥ 2 seeds, no claim smaller than the seed spread (S.44).
- **Next to every result:** the non-learning baseline (S.30) and the **human ceiling** (below). Baseline: `scripts/23_baseline.py`, two variants (val AP50 on the v1.2 labels: naive 0.010, tuned 0.642 [0.583, 0.701]); design, variants, failure analysis and limits in [reports/models/baseline/baseline_design.md](../../reports/models/baseline/baseline_design.md) (decision 51). It uses 60 video frames and cannot see bees that sit still, so it is a bar for "found the bee", not for long stays.
- **Implemented in `scripts/22_eval_masks.py`** (decision 49; usage and rules in its docstring): up to 1,000 detections per frame, AP checked against pycocotools on every run, operating point = best-F1 confidence on val (`--conf` on test), 2,000-resample bootstrap over frames within each light phase (+ sequences as sensitivity), test refused without `--final-test` and logged. Predictions in `data/predictions/` (from `scripts/24_predict.py`, decision 53); scores in `reports/models/<model>/eval/`, run log in `reports/models/runs.csv`.

## Crowds in tracking (proposal for Phase 4)
With the crowd class dropped (decision 56) the detector no longer marks crowds, so Phase 4 must decide where crowd information comes from ([open questions](../open-questions.md)). The idea: a bee whose track disappears into a crowd is not "gone": its stay is **right-censored** ("≥ t", `end_type` = crowd); a bee appearing out of a crowd gets a **left-censored** stay (like D4). Re-linking (D3) may join a track only if it leaves the crowd at the same side shortly after and only one bee left; otherwise the identity is unknowable even for a human, so censoring is the honest answer and survival analysis handles it. Without crowd information these cases are just "lost tracks" (D5, ambiguous).

## Level 2 – tracking (GT clips, Phase 4, minimal)
- HOTA with its association part AssA (Luiten et al. 2021); IDF1 secondary; not MOTA (counts each ID switch once, dominated by detection errors). Needs per-frame IDs → only if time allows (2 fps keyframes).
- Fallback from the stay GT: predicted stays per GT stay (fragmentation), merged stays.

## Level 3 – the system output (stays and lingering, Phase 4–5) – headline of the project
Ground truth = a **stay log** per GT clip, clicked by hand with `scripts/30_stay_clicker.py` under [stay protocol v1](stay_protocol_v1.md) (no model pre-labels, S.46): per stay start/end frame and point, `start_censored`, `end_type` (flew off / walked off / entered hive / image border / into crowd / clip end). ~10–20 s per stay.
- **Matching:** spatial gate (~1 bee length at start/end) + Hungarian matching on temporal IoU of the on-board intervals (match if tIoU ≥ 0.1; also report share with tIoU ≥ 0.5).
- **(a) Dwell time per stay:** error = predicted − true duration on fully observed stays; median and p10/p90 of absolute and relative error (S.40–41); MAE and bias (mean signed error) as supplementary numbers (decision 76); Bland–Altman plot on log ratio. Only GT rows with `status = done` are scored; open marks are counted.
- **(b) Lingering identification = binary classification of stays, positive class = lingering (S.263):** precision, recall, F1 at τ; PR curve with predicted duration as score (AP, plus prevalence = AP of chance, S.255); F1 over a τ range as sensitivity. Censored GT stays shorter than τ are undecidable → excluded and counted. τ itself has no ground truth: this measures the pipeline, not τ.
- **(c) Beekeeper number:** share of lingering stays, predicted vs. true, with number of stays and lingering stays side by side; CI by cluster bootstrap over stays (only 2 clips = 2 windows, too few to bootstrap windows; say the CI is optimistic).
- **(d) Kaplan–Meier** predicted vs. true (stays with known start), difference in median and restricted mean dwell time up to ~30 s.

## Ground truth and n
- Stay GT clips (decision 69, `config/gt_clips_v1.json`): test **T1** 2123 seq 068–071 (120 s, even), **T2** 2123 031–033 (90 s, sunny), **T3** 2125 007–010 (120 s); val **V1** 2123 063–065 (90 s, even), **V2** 026–028 (90 s, sunny). The first plan (decision 21: 2123 070–071 and 2125 007–008, 60 s each, ~20–60 lingering stays in total → recall CI ±0.11–0.17) was too small and had no sunny clip. T1 and T3 contain the judgment-chosen clips of decision 21 (many cells occupied ≥ 30 s, S.180–184: lingering over-represented; state this on the slide); T2 was picked without looking (middle of the sunny test block).
- **Val GT clips V1 (2123 seq 063–065) and V2 (026–028)** (decisions 47, 69): the only allowed place to set re-linking gap/distance, the crowd rule's k and d, choose the D5 variant (decision 14 as written would decide on a test clip) and debug Level 3. Test answers are clicked from 17.11. but read only at the one-time test.
- τ fitted once on predicted stays from 2123 sequences outside the test blocks, frozen before the test GT is opened, applied unchanged to 2125 (decision 48).

## Human ceiling (annotator variability, S.206–212, MUST)
- **Frames (done 11.11.: F1 0.968, mask IoU median 0.91; M1 on the same frames 0.925):** 2 val frames re-labelled blind (`data/labelling/selfcheck/`, picked 10.11. at random, one per light phase, seed 20261110), scored against the first labels with the Level-1 pipeline: P/R/F1 at IoU 0.5, matched-IoU distribution, count difference. Run: `python scripts/22_eval_masks.py --pred data/labelling/selfcheck --name human_ceiling_selfcheck --out reports/models/human_ceiling/eval`. Hand labels have no confidence scores, so no AP. Where the second labelling says `bee_crowd` or `unsure`, first-labelling bees lying mostly (≥ 50 %) inside are ignored and counted, the same way the first labelling's crowd/unsure regions are (decision 50).
- **Stays:** seq 064 (30 s) inside V1 clicked twice (V1-blind, pass 2, another day), scored with the Level-3 metrics.

## Order of work
1. Level-1 scorer (ignore regions, bootstrap, subgroups) · 2. blind re-label of the 2 val frames · 3. baseline + detector, Level 1 · 4. stay clicker + Level-3 scorer · 5. val GT clip · 6. blind re-annotation of 30 s · 7. test GT clips (extended if needed) · 8. optional ID keyframes for HOTA.

## Slides (S.16)
| Slide | Numbers |
|---|---|
| Method | pipeline, three-level evaluation, human ceiling, n per level, label effort (round 1 by hand ~5 min/frame; round-2 correction not timed) |
| Results & Discussion | AP50 with CI (2123 vs 2125, baseline, human ceiling); lingering F1 + PR-AP; share error with CI; KM overlay; limitations: n, judgment-chosen clips, crowds at the slit, one unseen setup |

Sources: Luiten et al. 2021 (HOTA) https://doi.org/10.1007/s11263-020-01375-2 · Ristani et al. 2016 (IDF1) https://arxiv.org/abs/1609.01775 · Bland & Altman 1986 https://doi.org/10.1016/S0140-6736(86)90837-8 · Saito & Rehmsmeier 2015 (PR vs ROC) https://doi.org/10.1371/journal.pone.0118432 · Royston & Parmar 2013 (RMST) https://doi.org/10.1186/1471-2288-13-152 · Brown, Cai & DasGupta 2001 (binomial CIs) https://doi.org/10.1214/ss/1009213286 · COCO eval https://cocodataset.org/#detection-eval
