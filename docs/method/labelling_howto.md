# Labelling how-to (X-AnyLabeling 4.3.1, macOS)

Checked against the installed source and `~/.xanylabelingrc` on 10.11.2026. Rules for *what* to label: [annotation_policy_v1.2.md](annotation_policy_v1.2.md). **Current labels: `data/labelling_v1.2/round1|2/`** (decision 60): every further hand correction goes there; `data/labelling/` keeps the v1.1 labels as drawn and is no longer edited.

## Every session
1. Start: `cd ~/Dev/DHBWcode/tools && source xanylabeling-venv/bin/activate && xanylabeling --filename ~/Dev/DHBWcode/thehiveisreal/data/labelling_v1.2/round1` (or `round2`)
2. **Upload → Label Flags →** `~/Dev/DHBWcode/thehiveisreal/config/label_flags.yaml`. **Without this, editing a label silently deletes its `unsure` / `flying` flags** (the rc has `label_flags: null`).
3. Auto-save is off: save with ⌘S (or answer the "Save annotations?" prompt when switching images).

## Review one flagged pair (`reports/phase3/<check>.md` + `reports/phase3/<check>/review_overlaps_*.png`; round 2: `label_check_round2`)
1. In the file list (right), click or search the frame name.
2. Objects list = JSON order: shape number *n* in the report = row *n*. Clicking a row selects the shape. The status bar shows the cursor X/Y, so the report's position also works.
3. Zoom with the scroll wheel, ⌘F fits the window. To see one shape alone: untick other rows, or select a shape and press S (W brings it back).
4. Decide:
   - **two real bees, touching** → nothing to do (the converter gives shared pixels to the closer bee).
   - **one bee labelled twice** → select one, **fn+⌫** (forward Delete).
   - **mask leaked into the neighbour** → drag vertices; click on an edge adds a vertex; Shift+click or ⌫ over a vertex removes it; ⌥+drag erases vertices along the path (one shape selected).
   - **really a cluster** → delete one, double-click the other (or ⌘E), set label `bee_crowd`, check flags, OK.
5. ⌘S. Several pairs in one file: work from the highest shape number down (deleting shifts later numbers).
6. Note your verdict (ok / fixed / crowd) in the last column of the report (e.g. `reports/phase3/label_check_round2.md`), then tell Claude: the check is re-run under a new `--name` and, after all fixes, the converter with a new `--name`.

## Correct pre-labels (round 2 recipe, reusable for a round 3)
Frames open with the model's shapes: `bee` (conf ≥ 0.80, ~99 % right on val) and `bee_check` (0.50–0.80, listed first in the Objects list; the shape `score` is the model confidence). A leftover `bee_check` stops the converter ("unknown label").
1. Start as above, upload the label flags.
2. **Crowds first:** one `bee_crowd` polygon around each cluster you cannot split (policy rule 11); a `bee` inside it that is not clearly one bee: fn+⌫.
3. **Every `bee_check`:** a real single bee → ⌘E, pick `bee`, Enter (fix the outline if poor); not a bee or a duplicate → fn+⌫.
4. Skim the `bee` shapes for false ones (shadow, pole, two bees in one mask) and bad outlines. Add missed bees with SAM (`bee`; flags and `group_id` as in the policy). ⌘S.

(The blind self-check of two val frames for the human ceiling was done on 11.11., decision 43; its scores are in `reports/models/human_ceiling/`.)

## Pitfalls
- ⌫ alone deletes the vertex under the cursor, not the shape; deleting a shape is fn+⌫.
- ⌘A toggles the AI panel (not "select all"). With SAM loaded, Q/E/I/F/B are prompt keys; P/R/T start drawing modes; ⌘J returns to edit mode.
- Don't drag rows in the Objects list: that reorders shapes and their numbers.
- The Flags dock on the right is for *image* flags; shape flags are in the label editor (⌘E).
- Undo: ⌘Z (10 steps).

| Action | Key |
|---|---|
| Next / previous image | D / A |
| Save | ⌘S |
| Edit mode | ⌘J |
| Label + flags of a shape | ⌘E or double-click |
| Delete shape / vertex | fn+⌫ / ⌫ or Shift+click |
| Hide selected / show last hidden | S / W |
| Fit window | ⌘F |
