# Stay clicking protocol v1 (16.11.2026)

How the stay ground truth (Level 3, [evaluation plan](evaluation_plan.md)) is clicked with `scripts/30_stay_clicker.py`. **Frozen from 17.11.2026** (decision 69): val and test clips are clicked with exactly this version; any change = v2 + entry in [decisions.md](decisions.md). Decisions 47, 64, 67, 68, 69.

## What counts as a stay
- **One stay** = one bee from the first to the last frame in which it is on the board: the centre of its visible body lies inside the ROI v1 polygon (dashed blue line; [annotation policy v1.2](annotation_policy_v1.2.md)). Click the bee's body centre.
- **Start** = first frame on the board, **end** = last frame on the board. Duration = (end − start + 1) / 59.94 fps.
- A bee that goes into the hive and comes out again = two stays (D3, [research_lingering.md](research_lingering.md)).
- No model output is shown or used (lecture S.46). Only your own clicks are drawn.
- You do **not** track every frame: per bee you click the start, the end, and a few points in between (waypoints) so its dot can follow it. Waypoints are for orientation only; the scorer uses start and end.

## Start and end types
| Start (key) | `start_type` | censored | | End (key) | `end_type` | censored |
|---|---|---|---|---|---|---|
| Landed (1) | `landed` | no | | Flew off (1) | `flew_off` | no |
| Came out of the hive (2) | `from_hive` | no | | Walked off the front edge (2) | `walked_off_front` | no |
| Climbed on from below (3) | `climbed_on_front` | no | | Went into the hive (3) | `entered_hive` | no |
| Walked in from the side (4) | `image_border` | yes | | Left at the side (4) | `image_border` | yes |
| Came out of a crowd (5) | `from_crowd` | yes (`crowd`) | | Disappeared into a crowd (5) | `into_crowd` | yes |
| on the board in the first frame (auto) | `clip_start` | yes | | Lost it, not a crowd (6) | `lost` | yes |
| | | | | still there in the last frame (auto) | `clip_end` | yes |

`climbed_on_front` and `lost` were added to the decision-64 protocol and confirmed by David (decision 68).

## Crowd protocol (decision 64)
- A bee that disappears into a crowd and cannot be followed: end `into_crowd` (right-censored).
- A bee that comes out of a crowd and was not followed in: start `from_crowd` (left-censored).
- A bee you can follow through the crowd: one stay, no censoring.
- Bees that stay inside a crowd for the whole clip: not logged (cannot be scored).
- Flags: `wasp` (W) for wasps and other insects (logged, so their predicted stays can be excluded); `unsure` (U) when you are not sure the start and end belong to the same bee.

## Clips (`config/gt_clips_v1.json`, decision 69)
| Clip | Role | Sequences | Length | Light | Effort (est.) |
|---|---|---|---|---|---|
| V1 | val | 2123 seq 063–065 | 90 s | even | ~2.5–3 h |
| V2 | val | 2123 seq 026–028 | 90 s | sunny | ~2.5–3 h |
| T1 | test | 2123 seq 068–071 | 120 s | even | ~3–4 h |
| T3 | test | 2125 seq 007–010 | 120 s | other setup | ~2–3 h |
| T2 | test | 2123 seq 031–033 | 90 s | sunny | ~2.5–3 h |
| V1-blind | val, pass 2 | seq 064 inside V1 | 30 s | even | ~1 h |

Order = the start page's order: val first (the tracker is tuned on V1 and V2 from 18.11.), then test. V1-blind opens only after V1 is marked done, and should be clicked on another day than V1, so you do not remember your first clicks. Its window (seq 064) was drawn at random with seed 20261116 (`random.Random(20261116).choice([64, 65])`); it shows none of your V1 clicks.

Files: val → `data/ground_truth/stays_<clip>.csv`, test → `data/ground_truth/test/stays_<clip>.csv` (+ `.meta.json` each). **Test answers are read by no script and no agent before the freeze**, only by the one-time test scoring (decision 69). Every clip has its own file, so nothing can overwrite another clip; a second clicker on the same file is refused.

## How to click: mark, follow, add arrivals (decision 70)
Start: `.venv/bin/python scripts/30_stay_clicker.py`. The start page lists every clip with its progress; **Start** / **Continue** opens one, **← All clips** goes back. When a clip opens, the server decodes the whole clip into memory in the background ("loading frames … %" in the header; 40–60 s); playback is smooth once it says "frames ready". Every click is saved at once; stop any time with Ctrl+C. The sidebar always shows the current step.

1. **Mark (frame 0):** click every bee on the board (inside the dashed blue line) once. Nothing else: each gets an orange ring with a number ("marked, to follow"). Skip bees buried in a crowd for the whole clip.
2. **Follow:** press **Follow the N marked bees**. The tool takes them one by one, spotlights the bee and jumps to where you last saw it.
   - **Hold the mouse button on the bee and play** (Space; 0.5× is easier): the ring follows your pointer and the position is recorded 6 times per second. Let go to stop. Or jump **+1 s / +5 s** (keys `]`, `F`) and click the bee where it is now.
   - When it is gone: step back with `←` to its **last frame on the board** and press how it left: **Flew off (1) · Into the hive (2) · Walked off the front (3) · Left at the side (4) · Into a crowd (5) · Lost it (6)**. Still there at the end: **Still there at clip end** jumps to the last frame, then confirm.
   - The tool goes on with the next marked bee. **Skip, later** (`S`) postpones a bee; **Not a bee: delete** removes a wrong mark.
3. **Add arrivals:** play on. When a bee **without a dot** comes onto the board, step back to its **first frame on the board**, click it, choose how it came (1–5). You follow it right away; afterwards the tool returns to that frame.
4. **Mark clip done** when the whole clip is played through and every bee is followed (refused while marked bees are still open).

**Fixing:** in marking, click a dot to open that bee: follow it now / fix its end, go to its start, flags, delete. **Alt**-click starts a new bee right next to a dot. **H** hides the dots.

Dots: orange ring = marked, not followed yet; teal dot = followed to its end. A followed bee's dot moves along your recorded positions, so a bee without a dot is still to do.

Why no detector pre-marks: this file is the answer key the detector and tracker are scored against. Model pre-labels in val/test are forbidden (lecture S.46, AGENTS.md): the bees the detector misses would tend to stay missing in the key, and the score would come out too good.

CSV: one row per bee; `status` = `open` (marked, end not clicked yet) or `done`; only `done` rows are scored. The meta file records clicking time per session, the furthest frame reached and the done flag.
