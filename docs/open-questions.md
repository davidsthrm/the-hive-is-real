# Open questions

## Phase 3 (now)
- NVIDIA Spark: access still **unclear**; if it comes, use for full-fps inference, larger models, more seeds (cut-off ~20.11.).
- Model choice: YOLO26s-seg is set for M1 (decision 54); other sizes only as ablation on val. AGPL-3.0 (code and weights) to note in Discussion.
- SAM pre-labelling script (planned 05.11.): superseded, round 2 is pre-labelled by M1 through `24_predict.py` (decision 54).
- After learning curve: detector v1 enough, or round 3 (active learning on failure frames → split v2)?
- `environment.yml` (conda, Python 3.11, extra `torchcodec`/`ipykernel`) is out of sync with `.venv` (3.12.3, `requirements.txt`) and unused: update or delete? Low priority (found 10.11.).
- External-data experiment (A/B/C): ask Prof. Schutera first; newest dataset version (paper cites v6, link is v4). Only after detector v1.

- How the 05.11. labelling PNGs got their slightly different colours (decision 53) is unexplained; no longer matters for the pipeline (all models use `data/images_v2/`), but the old PNGs remain the ones shown in X-AnyLabeling.
- Baseline: re-tune later? Neighbours of the frozen setting (threshold 18, no hole filling) were as good on train within noise; not chased (decision 51).
- ~~Grey vs. crowd class (#48)~~ decided 11.11.: grey only (decision 56). Evidence from M1 on val: grey is as good or better in every measure: AP50 0.972 / 0.966 vs. 0.952 / 0.962 (paired difference +0.020 [+0.008, +0.042] for seed 0, +0.004 [−0.007, +0.014] for seed 1, so not clearly larger than the seed spread, S.44), but F1 0.950 / 0.943 vs. 0.927 / 0.934 and recall 0.96 / 0.93 vs. 0.91 / 0.91 in both seeds, board-count error median 1.5 / 1.0 vs. 3.0 / 3.5 bees. Recommendation: continue with grey only (one class, simpler). Open for later: crowd detections for crowd-censoring in tracking would then need another source (e.g. the board area covered by bee masks).
- **(David, decides) Wasps** (12.–15.11.): policy v1.1 has no rule for other insects, and David labelled wasps as `bee` in round 1 (also val/test). Claude's look (colour ranking of all 5,852 labelled bees): only a handful of wasp-like candidates; at ~40 px sunlit honeybees look yellow-banded too, so single frames rarely decide. Options: (a) **not labelled** (background; doubtful → `bee` + `unsure`) – recommended: a handful of examples is far too few to train a class, it keeps one class (S.74–76) and scope (bees' stays); (b) a `wasp` class – needs many labelled wasps; classmates' wasp detector could be cited, or named as a next step in the Discussion. Phase 5 risk either way: a wasp sitting on the board would count as a lingering 'bee' stay → the val GT stay log should note stays that are wasps. Becomes policy v1.2 rule 15 + label version v1.2.
- Pre-label quality (found 12.11., model `y26s_grey_n10_s0`, round 2): 3.2 duplicate pairs per frame (> 50 % overlap; 88 of 95 are `bee_check` + `bee_check`, mostly in crowds), 0.9 shapes per frame above 1.8 × the median bee area (two bees or a ball in one mask). Duplicates come from NMS on boxes at IoU 0.7. For a later round: drop duplicates by mask overlap in `24_predict.py --prelabel`. Leftovers in round 2 are caught by `21_check_labels.py` (overlaps > 20 %) in step D.
- ~~Pre-label scheme for round 2~~ decided 11.11. (decision 56): ≥ 0.80 `bee`, 0.50–0.80 `bee_check`, below 0.50 dropped.
- **(David, decides after the learning curve) More train frames than the 40 of split v1?** Possible: 53 train sequences of 2123, only 40 used (13 untouched: 17, 22, 38, 42, 46, 49, 53, 57, 61, 76, 79, 83, 87), and only 8 of the 40 train frames are sunny while sunny is the weaker light phase on val (F1 0.939 vs. 0.960). Extra frames need `split_v2.json` (v1 frozen; val and test stay identical, so all scores stay comparable) and come from 2123 train blocks only (2125 stays the unseen test setup). Recommendation: decide on the 10 / 20 / 40 learning curve; if it still rises, round 3 = ~30 frames from the untouched sequences, sunny-weighted, pre-labelled the same way (~1 h with pre-labels), labelled in parallel to Phase 4.
- Evaluation: test GT clips long enough? Decide after counting lingering stays in the val GT clip (#47).
- Training ablations on val after M1 (decision 54): `rect=True` instead of mosaic; `mask_ratio` 2 (ran out of memory at batch 2 on the T4, decision 55: only with batch 1 or a bigger GPU); NMS-free head (`nms=False`); model size n/m. Kaggle verified (11.11.): T4 with 14.9 GB, peak 10.7–11.4 GB at mask_ratio 4 and batch 4, 15–17 min per run (242–273 epochs, early stop).

## Later phases
- Phase 4: re-linking max gap and distance (D3); tracker metric focused on association (HOTA candidate, Luiten et al. 2021); which hand-annotated clip checks D5 (the tracking GT clips of #21?). Ultralytics 8.4.208 has six built-in trackers (botsort, bytetrack, ocsort, deepocsort, fasttrack, tracktrack; default tracktrack, [research_training.md](research_training.md)): choose one on the val GT clip and always name it explicitly.
- Phase 5: censoring-aware maximum-likelihood mixture fit and one-vs-two-process test (Sibly's ANOVA has no censoring); τ range for sensitivity; limit time L for the restricted mean, reported with P(L). See [research_lingering.md](research_lingering.md).
- Renderer: plain OpenCV on saved tracks (suggested); export H.264 so Keynote/PowerPoint can play it (ffmpeg not installed yet).
- τ value (Phase 5); what if the one-process model is not rejected (no separate lingering group)? → report that + sensitivity range.
- How to label track IDs efficiently for the GT clips (keyframes, review tool): Phase 4. Caveat: a cell can stay occupied because bees take turns.
- Smoothing short in/out flicker at the ROI border: Phase 4.
- Which lingering behaviours occur in our clips (late August, two setups) — motivation only, no classification.
- Demo clip: German vs. English labels, length (10–20 s?), slide 2 or 3.
- NVIDIA Spark access (cut-off ~20.11.).
- Current phase deadlines: original Gantt (22.10.) outdated after renumbering; current dates **unclear** (see Notion "Türsteher" tasks).
- Exact final wording of registered title: **unclear**.
- Sources: one 2025 paper's author list unconfirmed (research_lingering.md lists all five Sledevič authors; check against the PDF, then close); Slater & Lester (1982) only cited via Sibly; 1952 primary source not accessed (library needed).
