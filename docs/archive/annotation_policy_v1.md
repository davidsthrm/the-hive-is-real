# Annotation policy v1

> **Archived 12.11.2026 (decision 58): superseded by [annotation_policy_v1.1.md](annotation_policy_v1.1.md) (itself superseded by [v1.2](../method/annotation_policy_v1.2.md))**, which contains rules 1–11 below word for word plus the conversion rules 12–14. Kept for data lineage: split v1 and the round-1 labels were made under this version. Content below unchanged.

Project: Die Türsteher – Verweildauer von Bienen auf dem Flugbrett
Version: 1 (2026-11-05), tested on 5 board crops (rec 2123 seq 020, 050, 070; rec 2125 seq 007, 018).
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

## Test results (v1)

- 289 single bees, 21 crowd regions in 5 crops; crowds cover 2–7 % of the ROI area, bees 15–26 %.
- About 4–5 s per bee, about 5 min per frame (SAM click for free bees, box prompt in crowds).
- Known limitation: in dense clusters at the entrance even a human cannot separate single bees (small bees, brown on brown wood, overlap); tracking loses IDs there.

## Changes since draft v0.1

- Rule 4: wings included (SAM includes them; trimming by hand costs too much time).
- Rule 6: overlaps resolved by the converter instead of by hand (33 of 42 overlaps were < 5 %).
- Rule 10: examples added.
- Rule 11: new (crowd regions).
