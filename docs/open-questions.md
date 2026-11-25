# Open questions

Only what is still open. Decided questions are in [decisions.md](decisions.md); items closed on 24.11. are archived verbatim in [archive/open_questions_closed_2026-11-24.md](archive/open_questions_closed_2026-11-24.md).

## Now (before the freeze, Thu 26.11.)
- **Is the whole slit an entrance? (David checks, 18.11.; decide before the freeze whether the slit-band variant is part of the frozen report, otherwise it is a Discussion point)** Many bees that vanish into the crowd at the slit probably enter the hive, and many bees coming out of it probably come out of the hive; in V1 they were clicked as *into a crowd* / *came out of a crowd* (censored), because it cannot be seen. If the whole width of the slit is an entrance: keep the clicking protocol as it is (frozen, consistent across clips) and resolve it in the analysis, like D5: crowd ends/starts **inside the slit band** are analysed twice, (a) censored, (b) as entering / leaving the hive (observed end/start). The slit band is known from the clicked position, so no re-clicking is needed, and the same rule applies to predicted tracks.
- **Optional val-only checks for the Q&A** (no frozen setting depends on them): naive share on today's scorer ([qa_prep.md](presentation/qa_prep.md) §4), crowd variants at Level 3 (§6), measured split leak (§1).

- **Stay protocol v1 text vs. the scorer (found 25.11., David):** the frozen protocol says "waypoints are for orientation only; the scorer uses start and end", but `36_eval_stays.py` gates on the position interpolated along the waypoints (and `36d`/`36f` use the path). Only the description is outdated, no clicking rule changes; recommendation: one line in decisions.md, the protocol file stays frozen. Background: [qa_prep.md](presentation/qa_prep.md) §9.

## After the one-time test (27.–30.11.)
- **Phase 5 (built 23.11., `scripts/40_survival.py`):** mixture fit, one- vs. two-process test (rejected one process, p 0.005), τ sensitivity and restricted mean (L = 30 s) done on non-test 2123; open: 2125 dwell times and share after the test (`--final-test`), how many stays are wasps (not measurable: the detector calls wasps bees).
- **Renderer / slides:** renderer v2 built 23.11. (`scripts/51_render_v2.py`, H.264 via OpenCV `avc1`, no ffmpeg needed); open: demo clip choice (10–20 s of V1 or a train sequence before the test). (Which lingering behaviours occur in our clips: closed 25.11., decision 90.)

## Discussion and admin
- **Licence:** Ultralytics code and weights are AGPL-3.0: name it in the Discussion.
- **Why the 05.11. labelling PNGs differ in colour** (decision 53) is unexplained; irrelevant for the pipeline (everything uses `data/images_v2/`), but X-AnyLabeling still shows the old PNGs.
- **Admin:** current phase deadlines (the 22.10. Gantt is outdated, see Notion "Türsteher" tasks); exact final wording of the registered title; sources: one 2025 paper's author list unconfirmed, Slater & Lester (1982) only cited via Sibly, the 1952 primary source needs the library.
