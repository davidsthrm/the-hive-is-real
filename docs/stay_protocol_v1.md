# Stay clicking protocol v1 (16.11.2026)

How the stay ground truth (Level 3, [evaluation plan](evaluation_plan.md)) is clicked with `scripts/30_stay_clicker.py`. Frozen before the test (STATUS freeze list): the test clips are clicked with exactly this version; a change after the freeze = v2 + entry in [decisions.md](decisions.md). Decisions 47, 64, 67, 68.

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

## Clips
| Clip | Command | Output (`data/ground_truth/`, never leaves the Mac) |
|---|---|---|
| val 2123 seq 064–065, 60 s | `.venv/bin/python scripts/30_stay_clicker.py` | `stays_rec2123_seq064-065.csv` |
| val blind re-click, 30 s (human ceiling), on another day | `.venv/bin/python scripts/30_stay_clicker.py --pass 2 --end-s 30` | `stays_rec2123_seq064-065_pass2.csv` |
| test 2123 seq 070–071, 2125 seq 007–008 (after the freeze only) | `... --rec 2123 --seqs 70 71 --test-clip` | `stays_rec2123_seq070-071.csv`, … |

The blind window is seq 064 (seconds 0–30), drawn at random with seed 20261116 (`random.Random(20261116).choice([64, 65])`). Pass 2 loads only its own file.

## How to click: one bee at a time
The command opens the tool in your browser (a local page; frames come from the Python server, nothing leaves the Mac). Stop with Ctrl+C in the terminal. Every bee is saved the moment you finish it, and the next start continues where you left off. The sidebar always says what to do next.

**A · bees already on the board at frame 0** (the tool starts there)
1. Click a bee that has **no dot**. Its start is set to "already there" automatically.
2. A spotlight and a ring mark it. Press **Space** to play (or step with **→**, **]** = 1 s). Whenever the bee walks out of the ring, **click it**: that keeps its dot on it later.
3. When it leaves the board: pause, step back with **←** to the **last frame it is still on the board**, press **E**, click it, choose how it left (1–6).
   If it is still there at the end: **Still on the board at clip end**, then click it.
4. The tool jumps back to frame 0, and the bee now has a numbered dot. Take the next bee without a dot. Done with A when every bee on the board has a dot (skip bees buried in a crowd for the whole clip).

**B · new arrivals**
5. Play on. When a bee **without a dot** comes onto the board: pause, step back to its **first** frame on the board, click it, choose how it came (1–5), then follow it as in steps 2–3. The tool returns to that frame afterwards.

**Fixing:** click a dot to open that bee: go to its start or end, toggle wasp/unsure, follow it again to fix the end, or delete it. **Alt**-click starts a new bee even right next to a dot. **H** hides the dots to see the bees clean.

Tips: the strip under the video shows how many logged bees are on the board over time, and clicking it jumps there. The magnifier (sidebar) shows 3× around the mouse pointer. Your active clicking time is recorded per session (label effort for the Method slide).
