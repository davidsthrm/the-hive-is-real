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

## How to click: one bee at a time
Start: `.venv/bin/python scripts/30_stay_clicker.py`. It opens the start page in your browser (a local page; frames come from the Python server, nothing leaves the Mac): every clip with its progress; click **Start** / **Continue**. **← All clips** goes back, **Mark clip done** when every bee on the board of that clip has a dot. Stop with Ctrl+C in the terminal. Every bee is saved the moment you finish it, and the next start continues where you left off. The sidebar always says what to do next.

**A · bees already on the board at frame 0** (the tool starts there)
1. Click a bee that has **no dot**. Its start is set to "already there" automatically.
2. A spotlight and a ring mark it. Press **Space** to play (or step with **→**, **]** = 1 s). Whenever the bee walks out of the ring, **click it**: that keeps its dot on it later.
3. When it leaves the board: pause, step back with **←** to the **last frame it is still on the board**, press **E**, click it, choose how it left (1–6).
   If it is still there at the end: **Still on the board at clip end**, then click it.
4. The tool jumps back to frame 0 (the first frame of the clip), and the bee now has a numbered dot. Take the next bee without a dot. Done with A when every bee on the board has a dot (skip bees buried in a crowd for the whole clip).

**B · new arrivals**
5. Play on. When a bee **without a dot** comes onto the board: pause, step back to its **first** frame on the board, click it, choose how it came (1–5), then follow it as in steps 2–3. The tool returns to that frame afterwards.

**Fixing:** click a dot to open that bee: go to its start or end, toggle wasp/unsure, follow it again to fix the end, or delete it. **Alt**-click starts a new bee even right next to a dot. **H** hides the dots to see the bees clean.

Tips: the strip under the video shows how many logged bees are on the board over time, and clicking it jumps there. The magnifier (sidebar) shows 3× around the mouse pointer. Your active clicking time is recorded per session (label effort for the Method slide).
