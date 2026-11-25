# Annotation policy v1.2

Project: Die Türsteher – Verweildauer von Bienen auf dem Flugbrett
Version: 1.2 (2026-11-15). Rules 1–14 are unchanged from v1.1 (2026-11-10, archived in [`archive/annotation_policy_v1.1.md`](../archive/annotation_policy_v1.1.md); rules 1–11 date back to v1 of 2026-11-05, [`archive/annotation_policy_v1.md`](../archive/annotation_policy_v1.md)); v1.2 adds rule 15 on other insects (decision 60). Labels: `data/labelling_v1.2/` (built by `scripts/26_label_version.py`).
Tool: X-AnyLabeling 4.3.1 with SAM 2.1 Small (local). Living version with discussion: Notion page "Data & Annotation Policy".
Example close-ups E1–E11: `reports/dataset/exploration/policy/` (local only, dataset licence forbids redistribution).

## Classes and flags

- Classes: `bee`, `bee_crowd` (`config/labels.txt`)
- Flags per `bee`: `flying`, `unsure` (`config/label_flags.yaml`)
- Optional flags if they ever occur: `drone`, `dead`
- Source of truth: the X-AnyLabeling `.json` files (COCO export drops the flags); our converter writes COCO including flags.

## Rules

1. **Label every bee in the labelling image, also outside the ROI** (E5 hive wall, E10 grass). Whether a bee is on the board is computed afterwards from its mask and `config/roi.json`, so an ROI change never forces relabelling.
2. **On the board = the centroid of the visible mask lies inside the ROI polygon** (`config/roi.json`). Used for tracking and evaluation, not while labelling.
3. **What is one bee:** every recognisable bee with at least about a third of its body visible (about 15 px along the body in 2123, about 20 px in 2125), including bees cut by the image border (E3) and bees half in the slit (E2). Label only the visible part. Smaller fragments are not labelled.
4. **Mask = the whole visible bee including wings** (folded and spread, E11) and pollen loads. Not legs, not antennae, never the shadow (E7).
5. **Occlusion: mask only what is visible**, never guess hidden parts (E6 pole, E1 other bees). A bee split into two visible pieces by an occluder is one instance with two parts.
6. **Touching and overlapping bees** (E1): each bee gets its own mask. Small overlaps along shared edges are fine while labelling; the converter gives each shared pixel to the bee whose centre is closer and lists overlaps above 20 % of the smaller mask for review.
7. **Bees seen through the hole in the metal plate** (E4) are not labelled: they are inside the hive.
8. **Flying bees** (E9): label if recognisable, flag `flying` (motion blur, blurred wings, no contact with a surface).
9. **Drones and dead bees:** none seen so far. If they occur, label as `bee` with flag `drone` or `dead` (a dead bee would create an endless "stay").
10. **`unsure`** when you hesitate: is it a bee at all, where does it end, one bee or two. Unsure bees stay in the labels but are ignored when scoring the model. Meant to be rare.
11. **Crowd regions:** where single bees cannot be told apart with confidence, one polygon around the whole cluster, label `bee_crowd`. Clearly separable bees, also at the edge of a cluster, are labelled individually. Exported with `iscrowd = 1`.

## Conversion (new in v1.1, `scripts/20_convert_labels.py`)

12. **One clean mask per bee**, computed once at full resolution and used for every export: polygons → masks; shapes with the same `group_id` = one bee with several parts (rule 5); shared pixels → bee with the closer centre (rule 6); then a **morphological opening with a 5 × 5 elliptical kernel** that trims legs, antennae and slivers of neighbours (rule 4). Chosen on train + val frames only (decision 40): median 0.8 % of a mask's pixels change, no bee is deleted (if one were, its unopened mask is kept).
13. **Scoring (COCO, exact RLE masks):** `bee_crowd` regions and `unsure` bees are ignore regions (`iscrowd = 1`): a detection there counts neither as right nor as wrong (rules 10, 11). Flags are kept as attributes.
14. **Training (YOLO-seg, train + val only):** `unsure` bees are normal bees. `bee_crowd` pixels that belong to no labelled bee are filled with grey (114) in the training copies and get no label, so the model is neither punished nor rewarded there (decision 41; switch `--crowd class` keeps them as a second class instead). Original images stay unchanged.

## Other insects (new in v1.2)

15. **Wasps and other insects are not labelled:** they are background, not bees. A model detection on one counts as a false alarm, and a wasp must never become a bee's stay on the board. If you cannot tell whether an insect is a bee or a wasp: `bee` + `unsure` (rule 10), so the scoring ignores it. Found 15.11.: 2 wasps had been labelled as bees in round 1 (one val, one test); removed in label version v1.2 (`config/label_fixes_v1.2.csv`).

## Test results (v1)

- 289 single bees, 21 crowd regions in 5 crops; crowds cover 2–7 % of the ROI area, bees 15–26 %.
- About 4–5 s per bee, about 5 min per frame (SAM click for free bees, box prompt in crowds).
- Known limitation: in dense clusters at the entrance even a human cannot separate single bees (small bees, brown on brown wood, overlap); tracking loses IDs there.

## Changes in v1.2

- Rule 15 added (other insects). Round-1 labels checked for wasps: colour ranking of all 5,852 labelled bees, top 60 crops reviewed by David; 2 wasps found and removed (one val, one test), nothing else changed. Effect on val: one bee fewer, scores change by ≤ 0.002 AP50.

## Changes in v1.1

- Rules 12–14 added (conversion). No labelling rule changed, so no relabelling.
- Decision 31 planned to choose the kernel on the 5 tool-test frames; 3 of them are test frames (2 from 2125), so it was chosen on train + val instead (evaluation protocol).

## Changes since draft v0.1

- Rule 4: wings included (SAM includes them; trimming by hand costs too much time).
- Rule 6: overlaps resolved by the converter instead of by hand (33 of 42 overlaps were < 5 %).
- Rule 10: examples added.
- Rule 11: new (crowd regions).
