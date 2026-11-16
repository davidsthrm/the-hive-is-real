# Open questions

Only what is still open. Decided questions are in [decisions.md](decisions.md).

## Now (Phase 3)
- **Round 3 / split v2? (David)** Learning curve (decision 63): n10 → n40 gives +0.010–0.012 AP50, F1 is near the human ceiling, outlines do not improve. **Recommendation: no round 3**; the time goes to Phase 4. If ever: ~30 sunny-weighted frames from the 13 untouched 2123 train sequences (17, 22, 38, 42, 46, 49, 53, 57, 61, 76, 79, 83, 87), `split_v2.json`.
- **Crowds in tracking (Phase 4, David decides):** the detector no longer marks crowds (decision 56). Where does a track that vanishes into a crowd end? Options in [STATUS](STATUS.md) Phase 4 plan; crowd information could come from the board area covered by bee masks.
- **Pre-label quality for a possible round 3:** 3.2 duplicate pairs per frame (> 50 % overlap, mostly two `bee_check` in crowds; cause: NMS on boxes at IoU 0.7) and 0.9 shapes per frame above 1.8 × the median bee area. Fix in `24_predict.py --prelabel` by dropping duplicates by mask overlap.
- **Model comparison side track (David: yes in principle, 16.11.):** YOLOv8s-seg and YOLO11s-seg vs. YOLO26s (n40, 2 seeds), YOLO26s without augmentation, crowd class at n40, zero-shot SAM 3 (text prompt "bee"; check weights access, licence, CPU time first), external data only with the Prof's OK; plan in [STATUS](STATUS.md). Further ablations if time: `rect=True`, `mask_ratio` 2 (batch 1 or bigger GPU, decision 55), NMS-free head (`nms=False`), model size n/m.
- **Q&A prep: "Why YOLO26?"** (for Phases 7–9): instance masks (on-board = mask centroid, touching bees), the same pinned package brings the trackers for Phase 4, fine-tuning on 10–40 frames takes 15–40 min on a free T4, newest Ultralytics generation; evidence from the comparison side track; limits: AGPL-3.0, Ultralytics' own COCO claims only.
- **Baseline re-tune?** Neighbouring settings were as good on train within noise; not chased (decision 51).
- **NVIDIA Spark:** access unclear; if it comes (cut-off ~20.11.), use for full-fps inference, larger models, more seeds.
- **External data (decision 64):** Prof agreed (16.11.). Open: newest Sledevič dataset version (paper cites v6, link is v4); boxes only → masks via SAM box prompts, train only.
- **Licence:** Ultralytics code and weights are AGPL-3.0: name it in the Discussion.
- **Why the 05.11. labelling PNGs differ in colour** (decision 53) is unexplained; irrelevant for the pipeline (everything uses `data/images_v2/`), but X-AnyLabeling still shows the old PNGs.

## Later phases
- **Phase 4:** evaluation: are the test GT clips long enough? (decide after counting lingering stays in the val clip); re-linking max gap and distance (D3); tracker metric focused on association (HOTA candidate); smoothing of in/out flicker at the ROI border; how to label track IDs efficiently (a cell can stay occupied because bees take turns); six built-in trackers in Ultralytics 8.4.208, choose one on the val clip ([research_training.md](research_training.md)).
- **Phase 5:** censoring-aware mixture fit and one- vs. two-process test; τ range for sensitivity; limit time L for the restricted mean ([research_lingering.md](research_lingering.md)); what if the one-process model is not rejected (report that + the sensitivity range); how many stays are wasps.
- **Renderer / slides:** plain OpenCV on saved tracks, export H.264 for Keynote/PowerPoint (ffmpeg not installed); demo clip language and length (10–20 s); which lingering behaviours occur in our clips (motivation only, no classification).
- **Admin:** current phase deadlines (the 22.10. Gantt is outdated, see Notion "Türsteher" tasks); exact final wording of the registered title; sources: one 2025 paper's author list unconfirmed, Slater & Lester (1982) only cited via Sibly, the 1952 primary source needs the library.
