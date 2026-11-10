# Open questions

## Phase 3 (now)
- NVIDIA Spark: access still **unclear**; if it comes, use for full-fps inference, larger models, more seeds (cut-off ~20.11.).
- Model choice: YOLO26s-seg is set for M1 (decision 54); other sizes only as ablation on val. AGPL-3.0 (code and weights) to note in Discussion.
- SAM pre-labelling script (planned 05.11.): superseded, round 2 is pre-labelled by M1 through `24_predict.py` (decision 54).
- After learning curve: detector v1 enough, or round 3 (active learning on failure frames → split v2)?
- `environment.yml` (conda, Python 3.11, extra `torchcodec`/`ipykernel`) is out of sync with `.venv` (3.12.3, `requirements.txt`) and unused: update or delete? Low priority (found 10.11.).
- External-data experiment (A/B/C): ask Prof. Schutera first; newest dataset version (paper cites v6, link is v4). Only after detector v1.

- **(David, blocks local scoring)** The pyenv Python 3.12.3 was built without `_lzma` (xz was installed later), so `import torchvision` fails and with it Ultralytics training and prediction on the Mac. Fix: `pyenv install --force 3.12.3` (about 5 min; `.venv` keeps its packages), then `.venv/bin/python -c "import lzma, torchvision"`. Found by the debug run 10.11.; the debug run itself used a stub module, nothing in the repo depends on it.
- How the 05.11. labelling PNGs got their slightly different colours (decision 53) is unexplained; no longer matters for the pipeline (all models use `data/images_v2/`), but the old PNGs remain the ones shown in X-AnyLabeling.
- Baseline: re-tune later? Neighbours of the frozen setting (threshold 18, no hole filling) were as good on train within noise; not chased (decision 51).
- Crowd class (#48): does it lower bee AP50 on val? Are crowd detections stable enough frame to frame for crowd-censoring in tracking ([evaluation_plan.md](evaluation_plan.md))? Claude reports after the first runs.
- Evaluation: test GT clips long enough? Decide after counting lingering stays in the val GT clip (#47).
- Training ablations on val after M1 (decision 54): `rect=True` instead of mosaic; `mask_ratio` 1; NMS-free head (`nms=False`); model size n/m. Unverified on Kaggle until the first session: dataset path layout under `/kaggle/input` and whether an uploaded zip is unpacked (the notebook searches for `data.yaml` and unzips if needed), GPU type and run time.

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
