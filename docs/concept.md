# Concept – "Die Türsteher"

## Registered topic
- Title (registered 22.10.2026, course thread, first come first served): "Verweildauer von Bienen auf dem Flugbrett". Exact final wording **unclear**; one variant: "Verweildauer von Honigbienen auf dem Flugbrett mittels Detektion, Tracking und Überlebenszeitanalyse".
- Description: a trained bee detector with tracking measures how long individual bees stay on the landing board; stay durations are analysed with survival analysis to separate bees that pass through from bees that linger.

## Vision / goal
- Pipeline: instance-segmentation detector → multi-object tracking → stay duration per bee in the board ROI → survival analysis (Kaplan–Meier, censoring) → threshold τ → passing through vs. lingering → share of lingering bees.
- The trained model is the detector. The lingering yes/no comes from the τ threshold, not from a separate classifier (decided 22.10.2026; a learned yes/no model stays an optional stretch goal).
- Scope rule: measure *how long* bees stay, not *what* they do. Behaviour analysis is out of scope (classmates cover it). Stay strictly within the registered description.
- Closest prior work: Sledevič et al. 2025 (PLOS ONE) classifies landing-board behaviour; no work found that measures per-bee dwell time with survival analysis (literature gap for the Intro slide). Full literature review, definition and D1–D6: [research_lingering.md](research_lingering.md).

## Target users / stakeholders
- Beekeeper: share of lingering bees (+ count and traffic) per run and per 5-min window.
- Prof. Dr.-Ing. Mark Schutera (grader; course "Intelligence Engineering" / ML Systems module, DHBW).

## Course requirements (lecture slides 15–16)
- 15-min presentation + open Q&A, 01.12.2026, in German; project working language English.
- Format: open whiteboard, three slides or one page → chosen: 3 slides (Intro · Method · Results & Discussion).
- Contribution type: data engineering, annotation policy, prediction service or specialized tooling.
- Graded on: Introduction (motivation + literature) · Method (explanation and/or demonstration) · Results (what was achieved, how well) · Discussion (findings, limitations, next steps) · "Smart and Aesthetic".
- Lecture principles applied: model ≠ system (slide 22); version code, data and what produces it (slide 50); feature → metrics → data → methods, report distributions not means (slide 42); build vs. buy (slide 14).

## Constraints
- Solo project, ~25–30 h budget, ~4 weeks, parallel to other courses.
- Compute: MacBook M4 Pro (PyTorch MPS confirmed) + Kaggle GPU (free quota); DHBW NVIDIA Spark (VPN) optional, access date **unclear** (cut-off ~20.11.).
- Data licence CC-BY-NC-4.0, gated, no redistribution: no frames/labels in cloud tools, Git or Notion.

## Functional requirements
- Detect bees as instance masks on full-resolution board strips (bees ~35–45 px long).
- Track bees across frames; re-link on the board where possible.
- Measure stays inside the ROI (`config/roi.json`) with correct censoring.
- Estimate τ from data with sensitivity analysis.
- Output per run and per 5-min window: number of stays, number of lingering stays, share.
- Video renderer: v1 (Phase 4) masks, IDs, ROI, counter for debugging; v2 (Phase 6) dwell times, lingering highlight, "≥" for censored, share counter.

## Non-functional requirements
- Reproducible: versioned split, ROI and policy files; every training run logged.
- Test set used once (Phase 4).
- Honest metrics: mask AP on validation, bootstrap CIs on test, per subgroup (2123 sunny, 2123 even, 2125).

## Evaluation protocol (binding)
- **2125 never drives a decision:** model selection, early stopping and all settings come only from the 2123 validation set.
- **The test set is evaluated once,** at the end of Phase 4.
- **Generalisation result = gap between the 2123 test and the 2125 test.** It covers one unseen setup only, so don't claim more.
- **Allowed:** running the finished model on 2125 in Phase 5 to measure stay durations. That is using the model, not training or tuning it.
- **Scores always carry confidence intervals** from a bootstrap over frames.
