# Labelling how-to (X-AnyLabeling 4.3.1, macOS)

Checked against the installed source and `~/.xanylabelingrc` on 10.11.2026. Rules for *what* to label: [annotation_policy_v1.1.md](annotation_policy_v1.1.md).

## Every session
1. Start: `cd ~/Dev/DHBWcode/tools && source xanylabeling-venv/bin/activate && xanylabeling --filename ~/Dev/DHBWcode/thehiveisreal/data/labelling/round1`
2. **Upload → Label Flags →** `~/Dev/DHBWcode/thehiveisreal/reports/phase2/tooltest/label_flags.yaml`. **Without this, editing a label silently deletes its `unsure` / `flying` flags** (the rc has `label_flags: null`).
3. Auto-save is off: save with ⌘S (or answer the "Save annotations?" prompt when switching images).

## Review one flagged pair (`reports/phase3/label_check.md` + `reports/phase3/label_check/review_overlaps_*.png`)
1. In the file list (right), click or search the frame name.
2. Objects list = JSON order: shape number *n* in the report = row *n*. Clicking a row selects the shape. The status bar shows the cursor X/Y, so the report's position also works.
3. Zoom with the scroll wheel, ⌘F fits the window. To see one shape alone: untick other rows, or select a shape and press S (W brings it back).
4. Decide:
   - **two real bees, touching** → nothing to do (the converter gives shared pixels to the closer bee).
   - **one bee labelled twice** → select one, **fn+⌫** (forward Delete).
   - **mask leaked into the neighbour** → drag vertices; click on an edge adds a vertex; Shift+click or ⌫ over a vertex removes it; ⌥+drag erases vertices along the path (one shape selected).
   - **really a cluster** → delete one, double-click the other (or ⌘E), set label `bee_crowd`, check flags, OK.
5. ⌘S. Several pairs in one file: work from the highest shape number down (deleting shifts later numbers).
6. Note your verdict (ok / fixed / crowd) in the last column of `reports/phase3/label_check.md`, then re-run `scripts/21_check_labels.py` and, after all fixes, the converter with a new `--name`.

## Blind self-check (human ceiling, decision 43)
Two val frames, labelled a second time from scratch: `rec2123_seq027_f0300` (sunny) and `rec2123_seq065_f1500` (even), in `data/labelling/selfcheck/` (PNGs only).
1. **Stay blind:** before and during the re-label, don't open the round-1 JSONs of these two frames, the model overlays (`reports/phase3/figures/overlays_*`, they contain both frames) or any review sheet.
2. Start with `--filename ~/Dev/DHBWcode/thehiveisreal/data/labelling/selfcheck`, upload the label flags (step 2 above).
3. Label exactly as in round 1: same tool, SAM 2.1 Small, [policy v1.1](annotation_policy_v1.1.md) (`bee`, `bee_crowd`, `unsure` flag, `group_id` for split bees). No model pre-labels.
4. ⌘S on each frame; afterwards the folder holds two `.json` files next to the PNGs. Note the minutes per frame.
5. Score: `.venv/bin/python scripts/22_eval_masks.py --pred data/labelling/selfcheck --name human_ceiling_selfcheck` (or tell Claude). The F1 / AP50 between your two labellings is the ceiling no model can be measured above.

## Correct the round-2 pre-labels (decisions 56, 57)
Each round-2 frame opens with the model's shapes: `bee` (confidence ≥ 0.80, ~99 % right on val) and `bee_check` (0.50–0.80, listed first in the Objects list). Report: `reports/phase3/prelabel_round2.md`; the `score` of each shape is the model confidence.
1. Start with `--filename ~/Dev/DHBWcode/thehiveisreal/data/labelling/round2`, upload the label flags (step 2 above). Note the start time per frame.
2. **Crowds first:** draw one `bee_crowd` polygon around each cluster you cannot split into single bees (policy rule 11, as in round 1). Shapes inside it you can leave: every `bee_check` lying mostly (≥ 50 %) inside a `bee_crowd` region is removed in step D before conversion and listed in a report. A `bee` (no check) inside a crowd that is not clearly one bee: delete it (fn+⌫).
3. **Every other `bee_check`:** a real single bee → ⌘E (or double-click), pick `bee`, Enter; fix the outline if it is poor (drag vertices). Not a bee / a duplicate → fn+⌫.
4. **The `bee` shapes:** skim for false ones (shadow, part of the pole, two bees in one mask) and bad outlines; fix or delete.
5. **Missed bees:** add with SAM as in round 1 (label `bee`; `unsure` / `flying` flags and `group_id` as in the policy).
6. ⌘S, then write the minutes for this frame into `reports/phase3/round2_minutes.csv` (column `minutes`, optional `notes`).
A `bee_check` left outside crowds stops the conversion with "unknown label" and names the file, so nothing slips through.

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
