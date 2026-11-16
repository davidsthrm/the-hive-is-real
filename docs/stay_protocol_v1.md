# Stay clicking protocol v1 (16.11.2026)

How the stay ground truth (Level 3, [evaluation plan](evaluation_plan.md)) is clicked with `scripts/30_stay_clicker.py`. Frozen before the test (STATUS freeze list): the test clips are clicked with exactly this version; a change after the freeze = v2 + entry in [decisions.md](decisions.md). Decisions 47, 64, 67.

## What counts as a stay
- **One stay** = one bee from the first to the last frame in which it is on the board: the centre of its visible body lies inside the ROI v1 polygon (cyan line; [annotation policy v1.2](annotation_policy_v1.2.md)). Click the bee's body centre.
- **Start** = first frame on the board, **end** = last frame on the board. Duration = (end − start + 1) / 59.94 fps.
- A bee that goes into the hive and comes out again = two stays (D3, [research_lingering.md](research_lingering.md)).
- No model output is shown or used (lecture S.46). Your own clicks are drawn as thin lines (start green, end red) so you can see which bees are logged already.

## Start and end types
| Start key | `start_type` | censored | | End key | `end_type` | censored |
|---|---|---|---|---|---|---|
| 1 | `landed` (flew in) | no | | 1 | `flew_off` | no |
| 2 | `from_hive` (came out of the slit) | no | | 2 | `walked_off_front` (over the front edge) | no |
| 3 | `climbed_on_front` (from below the board) | no | | 3 | `entered_hive` | no |
| 4 | `image_border` (walked in from the side) | yes | | 4 | `image_border` | yes |
| 5 | `from_crowd` | yes (`crowd`) | | 5 | `into_crowd` | yes |
| auto | `clip_start` (on the board in the first frame) | yes | | 6 | `lost` (you lost it, not in a crowd, e.g. behind the pole) | yes |
| | | | | auto | `clip_end` (still on the board in the last frame) | yes |

## Crowd protocol (decision 64)
- A bee that disappears into a crowd and cannot be followed: end `into_crowd` (right-censored).
- A bee that comes out of a crowd and was not followed in: start `from_crowd` (left-censored).
- A bee you can follow through the crowd: one stay, no censoring.
- Bees that stay inside a crowd for the whole clip: not logged (cannot be scored).
- Flags: `wasp` (w) for wasps and other insects (logged, so their predicted stays can be excluded); `unsure` (u) when you are not sure the start and end belong to the same bee.

## Clips
| Clip | Command | Output (`data/ground_truth/`, never leaves the Mac) |
|---|---|---|
| val 2123 seq 064–065, 60 s | `.venv/bin/python scripts/30_stay_clicker.py` | `stays_rec2123_seq064-065.csv` |
| val blind re-click, 30 s (human ceiling), on another day | `.venv/bin/python scripts/30_stay_clicker.py --pass 2 --end-s 30` | `stays_rec2123_seq064-065_pass2.csv` |
| test 2123 seq 070–071, 2125 seq 007–008 (after the freeze only) | `... --rec 2123 --seqs 70 71 --test-clip` | `stays_rec2123_seq070-071.csv`, … |

The blind window is seq 064 (seconds 0–30), drawn at random with seed 20261116 (`random.Random(20261116).choice([64, 65])`). Pass 2 loads only its own file. Clicking pass 1 of that window must be finished before pass 2 starts.

## How to click (keys: `h` in the window)
1. Start the tool; it resumes from the CSV, everything is saved after every change, so stop any time (`q`).
2. **Frame 0 first:** for every bee on the board, press `s` and click it (start = `clip_start` automatically). Follow it (`.` / `>` / `l` or play with `space`) to its last frame on the board, press `e`, click it, press the end-type key.
3. Then work through the clip: when a new bee arrives on the board, step to its first frame on the board, `s`, click, start-type key; follow it; `e`, click, end-type key.
4. Corrections: right-click a drawn stay to select it; `g` / `G` jump to its start / end; `e` re-clicks its end; `w` / `u` toggle flags; `x x` deletes it.
5. Tip: work in passes, one strip of the board (left / middle / right) at a time, so no bee is missed in the crowded parts. Use the magnifier (`m`) in crowds.

The meta file records your active clicking time per session (label effort for the Method slide).
