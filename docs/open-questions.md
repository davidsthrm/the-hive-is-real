# Open questions

## Phase 3 (now)
- NVIDIA Spark: access still **unclear**; if it comes, use for full-fps inference, larger models, more seeds (cut-off ~20.11.).
- Model choice: YOLO26-seg (small) is the planned candidate, not final; AGPL-3.0 to note in Discussion.
- SAM pre-labelling script (planned 05.11.): built or not — **unclear**.
- After learning curve: detector v1 enough, or round 3 (active learning on failure frames → split v2)?
- `environment.yml` (conda, Python 3.11, extra `torchcodec`/`ipykernel`) is out of sync with `.venv` (3.12.3, `requirements.txt`) and unused: update or delete? Low priority (found 10.11.).
- External-data experiment (A/B/C): ask Prof. Schutera first; newest dataset version (paper cites v6, link is v4). Only after detector v1.

- `bee_crowd`: greyed out for detector v1 (decision 41). Claude watches the error analysis and tells David if a run with `--crowd class` looks worth it (crowds sit at the entrance slit, where lingering happens).
- Evaluation ([evaluation_plan.md](evaluation_plan.md)), for David to decide: (1) mask AP50 as the Level-1 headline, AP50:95 secondary; (2) add a val GT clip 2123 seq 064–065 for tuning re-linking, choosing the D5 variant and counting lingering stays; (3) fit τ only on stays outside the test sequences and freeze it before the test GT is opened; (4) extend the test GT clips within the test blocks if the val clip shows < ~30 lingering stays would result.
- Training settings to test first on val: `imgsz` 1088 (native width) and `mask_ratio` 2 instead of the defaults (at 640 / 4 a bee shrinks to ~7 × 3 px in the training masks); `retina_masks=True` at inference. Check that `data.yaml` without `path` resolves on Kaggle.

## Later phases
- Phase 4: re-linking max gap and distance (D3); tracker metric focused on association (HOTA candidate, Luiten et al. 2021); which hand-annotated clip checks D5 (the tracking GT clips of #21?). Ultralytics' default tracker may have changed (research 10.11. says TrackTrack); check which trackers are built in before choosing.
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
