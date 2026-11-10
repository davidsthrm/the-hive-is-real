# Open questions

## Phase 3 (now)
- NVIDIA Spark: access still **unclear**; if it comes, use for full-fps inference, larger models, more seeds (cut-off ~20.11.).
- Model choice: YOLO26-seg (small) is the planned candidate, not final; AGPL-3.0 to note in Discussion.
- SAM pre-labelling script (planned 05.11.): built or not — **unclear**.
- Mask smoothing (decision 31): kernel size still to be chosen on the 5 tool-test frames.
- After learning curve: detector v1 enough, or round 3 (active learning on failure frames → split v2)?
- External-data experiment (A/B/C): ask Prof. Schutera first; newest dataset version (paper cites v6, link is v4). Only after detector v1.

## Later phases
- τ value (Phase 5); what if the one-process model is not rejected (no separate lingering group)? → report that + sensitivity range.
- How to label track IDs efficiently for the GT clips (keyframes, review tool): Phase 4. Caveat: a cell can stay occupied because bees take turns.
- Smoothing short in/out flicker at the ROI border: Phase 4.
- Which lingering behaviours occur in our clips (late August, two setups) — motivation only, no classification.
- Demo clip: German vs. English labels, length (10–20 s?), slide 2 or 3.
- NVIDIA Spark access (cut-off ~20.11.).
- Current phase deadlines: original Gantt (22.10.) outdated after renumbering; current dates **unclear** (see Notion "Türsteher" tasks).
- Exact final wording of registered title: **unclear**.
- Sources: one 2025 paper's author list unconfirmed; 1952 primary source not accessed (library needed).
