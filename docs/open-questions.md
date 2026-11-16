# Open questions

Only what is still open. Decided questions are in [decisions.md](decisions.md).

## Now (Phase 3)
- **More train frames than the 40 of split v1? (David, after the learning curve)** 13 of the 53 train sequences of 2123 are untouched (17, 22, 38, 42, 46, 49, 53, 57, 61, 76, 79, 83, 87), and only 8 of the 40 train frames are sunny while sunny is the weaker phase on val. Extra frames need `split_v2.json` (val and test unchanged, so scores stay comparable) and come from 2123 train blocks only. Recommendation: decide on the 10 / 20 / 40 curve; if it still rises, round 3 = ~30 sunny-weighted frames from the untouched sequences, pre-labelled the same way, labelled in parallel to Phase 4.
- **Crowds in tracking (Phase 4, David decides):** the detector no longer marks crowds (decision 56). Where does a track that vanishes into a crowd end? Options in [STATUS](STATUS.md) Phase 4 plan; crowd information could come from the board area covered by bee masks.
- **Pre-label quality for a possible round 3:** 3.2 duplicate pairs per frame (> 50 % overlap, mostly two `bee_check` in crowds; cause: NMS on boxes at IoU 0.7) and 0.9 shapes per frame above 1.8 × the median bee area. Fix in `24_predict.py --prelabel` by dropping duplicates by mask overlap.
- **Training ablations on val** (after the learning curve): `rect=True` instead of mosaic; `mask_ratio` 2 (needs batch 1 or a bigger GPU, decision 55); NMS-free head (`nms=False`); model size n/m.
- **Baseline re-tune?** Neighbouring settings were as good on train within noise; not chased (decision 51).
- **NVIDIA Spark:** access unclear; if it comes (cut-off ~20.11.), use for full-fps inference, larger models, more seeds.
- **External-data experiment (A/B/C, decision 24):** ask Prof. Schutera first; the paper cites dataset v6, the link is v4. Only after detector v1.
- **Licence:** Ultralytics code and weights are AGPL-3.0: name it in the Discussion.
- **Why the 05.11. labelling PNGs differ in colour** (decision 53) is unexplained; irrelevant for the pipeline (everything uses `data/images_v2/`), but X-AnyLabeling still shows the old PNGs.

## Later phases
- **Phase 4:** evaluation: are the test GT clips long enough? (decide after counting lingering stays in the val clip); re-linking max gap and distance (D3); tracker metric focused on association (HOTA candidate); smoothing of in/out flicker at the ROI border; how to label track IDs efficiently (a cell can stay occupied because bees take turns); six built-in trackers in Ultralytics 8.4.208, choose one on the val clip ([research_training.md](research_training.md)).
- **Phase 5:** censoring-aware mixture fit and one- vs. two-process test; τ range for sensitivity; limit time L for the restricted mean ([research_lingering.md](research_lingering.md)); what if the one-process model is not rejected (report that + the sensitivity range); how many stays are wasps.
- **Renderer / slides:** plain OpenCV on saved tracks, export H.264 for Keynote/PowerPoint (ffmpeg not installed); demo clip language and length (10–20 s); which lingering behaviours occur in our clips (motivation only, no classification).
- **Admin:** current phase deadlines (the 22.10. Gantt is outdated, see Notion "Türsteher" tasks); exact final wording of the registered title; sources: one 2025 paper's author list unconfirmed, Slater & Lester (1982) only cited via Sibly, the 1952 primary source needs the library.
