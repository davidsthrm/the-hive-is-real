# Stay clicking protocol v1 (16.11.2026)

How the stay ground truth (Level 3, [evaluation plan](evaluation_plan.md)) is clicked with `scripts/30_stay_clicker.py`. **Frozen from 17.11.2026** (decision 69): val and test clips are clicked with exactly this version; any change = v2 + entry in [decisions.md](../decisions.md). Decisions 47, 64, 67, 68, 69.

## What counts as a stay
- **One stay** = one bee from the first to the last frame in which it is on the board: the centre of its visible body lies inside the ROI v1 polygon (dashed blue line; [annotation policy v1.2](annotation_policy_v1.2.md)). Click the bee's body centre.
- **Start** = first frame on the board, **end** = last frame on the board. Duration = (end − start + 1) / 59.94 fps.
- A bee that goes into the hive and comes out again = two stays (D3, [research_lingering.md](../research/research_lingering.md)).
- **Flying bees** (clarified 17.11., decision 74): on the board = sitting or walking on it. A stay starts in the first frame the bee **touches** the board (*Landed*) and ends in the last frame it still touches it before taking off (*Flew off*); bees in the air are not followed. Bees that only fly over the board or hover without landing are not marked, even inside the blue line.
- **Short hops** (decision 74): a bee that lifts off and lands again on the board within about 1 s, clearly the same bee, stays **one** stay; keep following. A longer flight ends the stay (*Flew off*); a later landing is a new stay.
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

## Clips (`config/gt_clips_v2.json`, decision 78; v1 = decision 69, kept for lineage)
| Clip | Role | Sequences | Scored | Light |
|---|---|---|---|---|
| V1 | val | 2123 seq 063–065 | 0–30 s: the tool ends there; *still there at the end* = still there at 30 s (decision 79) | even |
| T1 | test | 2123 seq 070–071 | 60 s | even |
| T3 | test | 2125 seq 007–008 | 60 s | other setup |
| V1b | val, pass 2 (blind) | V1 seconds 0–10 | 10 s | even |

V1b opens only after V1 is marked done; click it on another day. Its window was drawn at random among the three 10-s windows of 0–30 s (seed 20261116). It shows none of your V1 clicks. V2 and T2 (sunny) were dropped for time (decision 78).

Files: val → `data/ground_truth/stays_<clip>.csv`, test → `data/ground_truth/test/stays_<clip>.csv` (+ `.meta.json` each). **Test answers are read by no script and no agent before the freeze**, only by the one-time test scoring (decision 69). Every clip has its own file, so nothing can overwrite another clip; a second clicker on the same file is refused.

## How to click: mark, follow in batches, check (decisions 73, 75)
Start: `.venv/bin/python scripts/30_stay_clicker.py`. The start page lists every clip with its progress; **Start** / **Continue** opens one, **← All clips** goes back. When a clip opens, the server decodes the whole clip into memory in the background ("loading frames … %" in the header, 40–60 s; then playback is smooth). Every click is saved at once; stop any time with Ctrl+C. The sidebar shows only the current step.

1. **Mark** at frame 0: one click per bee you see inside the dashed blue line (orange ring with a number). Skip bees you cannot tell apart in a crowd. You do not need to catch every bee here: missed ones are added later.
2. **Follow** with **Follow N bees**: the tool takes the marked bees one by one and hides all other dots. Hold the mouse button on the bee and press Space (0.5× is easier): the ring follows your pointer; **letting go pauses the video** (then choose 1–6, or press again and Space to go on). Or **+5 s** (`F`) and click the bee where it is now. When it is gone: step back with `←` to its **last frame on the board** and choose **Flew off · Into the hive · Walked off the front · Left at the side · Into a crowd · Lost it** (keys 1–6), or **Still there at the end**. **Later** (`S`) postpones a bee, **Delete** removes a wrong mark. After the batch the tool returns to where you were marking.
3. **Play on, click new bees:** a bee without a dot → **click it right where you see it** (the video pauses; this click is kept as a point of its path). A spotlight stays on that spot while you step back with `←` (Shift 10 frames, `[` 1 s) until the bee is not on the board yet; then **click it in its first frame on the board** and choose how it came (1–5). **Enter** = the frame where you clicked is already its first frame. If it is still there at frame 0 (**0** jumps there), clicking it there sets "already there at clip start" without a question. Afterwards the tool returns to where you were searching. **Follow the marked ones every ~10 s of video** (step 2), so their dots move with them; otherwise a marked bee that walked away from its mark looks dot-less and could be marked twice. No detector helps place the marks (S.46: the answer key stays independent of the model).
4. **Check** at the end: **Check from the start** plays the clip again (1–2×). Every bee should carry a dot; click any bee without one. Then **Mark clip done** (top right). It runs quality checks first (decision 76): refused while marked bees are still open; warnings to confirm for possible double marks (two bees clicked within 8 px in the same frame), points outside the blue line, unsure flags, and a clip not played to its end.

**Zoom:** two-finger scroll up/down on the trackpad (or pinch) zooms around the pointer, 1–4×; two-finger sideways pans, Shift + scroll pans up/down; **R** resets. While following, the zoomed view moves with the bee. Clicks are always saved in full-resolution pixels.

**Dot next to its bee:** a dot moves in a straight line between your clicks, so it can drift (curved walks, +5 s jumps, "still there at the end" without a click). In marking, **drag the dot onto the bee**: that adds a correction point for this frame (logged as an update).

**Column mode (decision 78, recommended for step 3):** *Search column by column* splits the board into 6 columns (decision 80: the outer two 270 px wide, the crowded middle in four 135-px columns); the current one is zoomed 2×, the rest dimmed. Play and watch only that column; a bee without a dot → click it (find its first frame as usual), the view returns to the column afterwards. Each column keeps its own search progress; *Column n done → next* moves on. The clip is searched when all 6 columns reach the end of the scored window.

**A bee that comes back out of a crowd:** if you click an unmarked bee within 3 s and ~60 px of where a bee ended *into a crowd* (or *lost*), the tool asks *"Is this #n again?"*. OK = the same bee (its end is removed, you follow it on as one stay); Cancel = a new bee (*came out of a crowd*). Only say OK if you are sure (protocol v1).

**Fixing:** in marking, click a dot to open that bee: follow it now / fix its end, go to its start, flags, delete. **Alt**-click starts a new bee right next to a dot. **H** hides the dots.

Dots: orange ring = marked, not followed yet; teal transparent tint with a thin ring = followed to its end (it moves with the bee along your clicks). **C (tint)** shows only a stronger tint on every logged bee, without rings or numbers: any bee without a tint is not logged yet. Neighbouring bees stay visible. Use it in step 3 and in the check pass (the check button switches it on). While you follow a bee, all other dots are hidden. A followed bee's dot moves along your recorded positions, so a bee without a dot is still to do.

Why no detector pre-marks: this file is the answer key the detector and tracker are scored against. Model pre-labels in val/test are forbidden (lecture S.46, AGENTS.md): the bees the detector misses would tend to stay missing in the key, and the score would come out too good.

Paths: while following, the bee's recorded path is drawn as a trail; in marking, a selected bee shows its whole path, **T** shows the paths of all bees on the board. **Last actions** (sidebar) lists the latest marks, ends, fixes and deletes; a click jumps to that bee.

CSV: one row per bee; `status` = `open` (marked, end not clicked yet) or `done`; only `done` rows are scored. Every mark, end, change, delete and done is also appended to `stays_<clip>.log.jsonl` (audit trail, never rewritten). The meta file records clicking time per session, the furthest frame reached and the done flag.
