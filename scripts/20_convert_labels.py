"""Phase 3 step 1: convert the X-AnyLabeling labels into COCO (for our own scoring) and YOLO-seg (for training).

Run:  python scripts/20_convert_labels.py --dry-run            check and report only, writes nothing
      python scripts/20_convert_labels.py --images data/images_v2 --name v1.2_round12_img2      current labels (v1.2) + images
      python scripts/20_convert_labels.py --images data/images_v2 --crowd class --name v1.2_round12_img2_crowdclass
      python scripts/20_convert_labels.py --images data/images_v2 --crowd none --name v1.2_round12_img2_nocrowd
                                                                (detector comparison variants, decision 64)
      python scripts/20_convert_labels.py --labels data/labelling --images data/images_v2 --name v1.1_round1_reviewed_img2
                                                                (how the v1.1 conversions were made, decision 53)
Input:  <--labels>/round<N>/<file>.json (source of truth, only read; default data/labelling_v1.2 = current label version,
        data/archive/labelling_v1.1 = v1.1 labels as drawn, data/labelling_v1.2 = current), splits/split_v1.json
        images: <--images>/round<N>/<file>.png (default data/labelling, next to the labels; data/images_v2 = re-export)
Output: data/converted/<name>/coco/{train,val,test}.json   masks as compressed RLE, flags kept
        data/converted/<name>/yolo/{images,labels}/{train,val}/ + data.yaml   (= the Kaggle upload, no test)
        reports/dataset/labels/convert_report_<name>.md               numbers only, safe for Git
        <name> defaults to <policy>_round<rounds>, e.g. v1.2_round12. An existing output folder is never overwritten.

Why this way (annotation policy v1.1 rules 12-14, unchanged in v1.2; decisions 40-41):
- One clean mask per bee is computed once and both formats are written from it: overlaps resolved
  (policy rule 6: shared pixel -> closest bee centre), then a 5x5 elliptical opening that trims legs,
  antennae and slivers of neighbours (chosen on train + val frames only, never on test).
- COCO stores masks exactly (RLE). `bee_crowd` and `unsure` bees get iscrowd = 1, so the scoring
  ignores detections there instead of counting them right or wrong (policy rules 10, 11).
- YOLO has no ignore regions. With --crowd grey (default) crowd pixels that belong to no labelled bee
  are filled with grey (114, the Ultralytics padding value) in the YOLO image copies and get no label,
  so the model is neither punished nor rewarded there. --crowd class keeps them as class 1 instead;
  --crowd none leaves crowd pixels as they are, unlabelled (= "background": the comparison variant, decision 64).
  `unsure` bees stay normal bees in YOLO: they are bees, dropping them would teach "background".
- Only train and val go into the YOLO folder (decision 34: test never leaves the Mac).
"""
import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
from tuersteher.labels import (bbox, load_instances, mask_to_polygon, n_parts, open_masks, overlap_pairs,
                               polygon_mask, resolve_overlaps, rle)

ROOT = Path(__file__).resolve().parents[1]
POLICY = {"labelling": "v1.1", "labelling_v1.2": "v1.2"}   # label root folder -> policy it was made under
SPLIT_FILE = ROOT / "splits/split_v1.json"
GREY = 114
REVIEW_OVERLAP = 0.20   # policy rule 6: list overlaps above 20 % of the smaller mask

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--rounds", nargs="+", type=int, help="labelling rounds to convert (default: every round folder that has label files)")
ap.add_argument("--kernel", type=int, default=5, help="opening kernel size in px, 0 = off (default 5, decision 40)")
ap.add_argument("--crowd", choices=["grey", "class", "none"], default="grey",
                help="bee_crowd in YOLO: grey out (default), class 1, or none (left unmarked = background)")
ap.add_argument("--labels", type=Path, default=ROOT / "data/labelling_v1.2", help="root of round<N>/ label folders (default data/labelling_v1.2)")
ap.add_argument("--images", type=Path, help="root of round<N>/ image folders (default: the label root, next to the labels)")
ap.add_argument("--name", help="output folder name under data/converted/ (default v1.1_round<rounds>)")
ap.add_argument("--dry-run", action="store_true", help="convert and print the report, write nothing")
a = ap.parse_args()
LABELLING = a.labels if a.labels.is_absolute() else ROOT / a.labels
if LABELLING.name not in POLICY:
    sys.exit(f"Stopped: unknown label root {LABELLING.name}; known: {sorted(POLICY)}")
POL = POLICY[LABELLING.name]

split = {f["file"]: f for f in json.loads(SPLIT_FILE.read_text())["frames"]}
IMAGES = LABELLING if a.images is None else (a.images if a.images.is_absolute() else ROOT / a.images)
images_rel = str(IMAGES.resolve().relative_to(ROOT.resolve()))
rounds = a.rounds or sorted(int(p.name[5:]) for p in LABELLING.glob("round*") if p.is_dir() and any(p.glob("*.json")))
name = a.name or f"{POL}_round{''.join(map(str, rounds))}" + ("" if a.kernel == 5 and a.crowd == "grey" else f"_k{a.kernel}_{a.crowd}")
OUT = ROOT / "data/converted" / name
REPORT = ROOT / "reports/dataset/labels" / f"convert_report_{name}.md"
if not a.dry_run and OUT.exists():
    sys.exit(f"Stopped: {OUT.relative_to(ROOT)} exists and is never overwritten. Use --name for a new folder.")

coco = {s: {"info": {"policy": f"annotation_policy_{POL}", "labels": str(LABELLING.relative_to(ROOT)), "split": "split_v1", "opening_kernel": a.kernel,
                     "rounds": rounds, "images": images_rel, "note": "iscrowd=1 = ignore region (bee_crowd or unsure bee)"},
            "images": [], "annotations": [], "categories": [{"id": 1, "name": "bee"}]} for s in ("train", "val", "test")}
yolo = {"train": [], "val": []}           # (image to write, label lines, file name)
stats = {s: dict(images=0, bees=0, unsure=0, flying=0, crowds=0, grey_px=0) for s in coco}
unlabelled, overlaps_big, notes, changed, roundtrip = [], [], [], [], []
n_pairs = n_small = reassigned = split_by_open = multipart = 0
ann_id = img_id = 0

for rnd in rounds:
    for png in sorted((IMAGES / f"round{rnd}").glob("*.png")):
        meta = split.get(png.name)
        if meta is None:
            sys.exit(f"Stopped: {png.name} is not in {SPLIT_FILE.name}")
        if meta["round"] != rnd:
            sys.exit(f"Stopped: {png.name} lies in round{rnd} but split file says round {meta['round']}")
        js = LABELLING / f"round{rnd}" / png.with_suffix(".json").name
        if not js.exists():
            unlabelled.append(png.name); continue
        s = meta["split"]
        d, inst = load_instances(js)
        img = cv2.imread(str(png))
        h, w = img.shape[:2]
        assert (d["imageWidth"], d["imageHeight"]) == (w, h), (js.name, d["imageWidth"], d["imageHeight"], w, h)
        bees = [i for i in inst if i.label == "bee"]
        crowds = [i for i in inst if i.label == "bee_crowd"]
        multipart += sum(len(b.shape_ids) > 1 for b in bees)

        pairs = overlap_pairs(bees)
        n_pairs += len(pairs); n_small += sum(f < 0.05 for *_, f in pairs)
        for i, j, px, f in pairs:
            if f > REVIEW_OVERLAP:
                ys, xs = np.nonzero(bees[i].mask & bees[j].mask)
                overlaps_big.append((png.stem, bees[i].shape_ids, bees[j].shape_ids, px, f, int(xs.mean()), int(ys.mean())))
        reassigned += resolve_overlaps(bees)
        parts_before = [n_parts(b.mask) for b in bees]
        open_masks(bees, a.kernel)
        split_by_open += sum(n_parts(b.mask) > p for b, p in zip(bees, parts_before))
        changed += [b.opened_changed for b in bees]
        notes += [(png.stem, b.shape_ids, b.note) for b in bees if b.note]

        img_id += 1
        coco[s]["images"].append({"id": img_id, "file_name": png.name, "width": w, "height": h, "rec": meta["rec"],
                                  "seq": meta["seq"], "frame": meta["frame"], "phase": meta["phase"],
                                  "crowding": meta["crowding"], "round": rnd, "source": "hand" if rnd == 1 else "model+hand"})
        st = stats[s]; st["images"] += 1; st["crowds"] += len(crowds)
        lines = []
        for inst_ in bees + crowds:
            unsure = bool(inst_.flags.get("unsure"))
            is_crowd = inst_.label == "bee_crowd"
            ann_id += 1
            coco[s]["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": 1, "segmentation": rle(inst_.mask),
                "area": int(inst_.mask.sum()), "bbox": bbox(inst_.mask), "iscrowd": int(is_crowd or unsure),
                "attributes": {"orig_class": inst_.label, "flags": inst_.flags, "source_shapes": inst_.shape_ids,
                               "n_parts": n_parts(inst_.mask), "opening_changed": round(inst_.opened_changed, 4)}})
            if not is_crowd:
                st["bees"] += 1; st["unsure"] += unsure; st["flying"] += bool(inst_.flags.get("flying"))
            if s in yolo and (not is_crowd or a.crowd == "class"):
                poly = mask_to_polygon(inst_.mask)
                back = polygon_mask(poly, h, w)
                roundtrip.append((back & inst_.mask).sum() / (back | inst_.mask).sum())
                xy = np.clip(poly / [w, h], 0, 1).ravel()
                lines.append(f"{int(is_crowd)} " + " ".join(f"{v:.6f}" for v in xy))
        if s in yolo:
            out_img = img
            if a.crowd == "grey" and crowds:
                grey = np.any([c.mask for c in crowds], axis=0) & ~np.any([b.mask for b in bees] or [np.zeros((h, w), bool)], axis=0)
                out_img = img.copy(); out_img[grey] = GREY; st["grey_px"] += int(grey.sum())
            yolo[s].append((out_img, lines, png.name))

# ---------------------------------------------------------------- report
ch = np.array(changed) if changed else np.zeros(1)
rt = np.array(roundtrip) if roundtrip else np.ones(1)
R = [f"# Label conversion report – {name}", "",
     f"Settings: rounds {rounds}, policy {POL} (labels `{LABELLING.relative_to(ROOT)}`), opening kernel {a.kernel} px (ellipse), crowd in YOLO = {a.crowd}, split v1, images from `{images_rel}`.",
     f"Written by `scripts/20_convert_labels.py`{' (dry run, nothing written)' if a.dry_run else ''}. Numbers only; no images or labels.", "",
     "## Counts per split", "", "| split | images | bees | unsure (ignored in scoring) | flying | crowd regions | greyed px in YOLO copy |",
     "|---|---|---|---|---|---|---|"]
R += [f"| {s} | {v['images']} | {v['bees']} | {v['unsure']} | {v['flying']} | {v['crowds']} | {v['grey_px'] if s in yolo else '–'} |" for s, v in stats.items()]
R += ["", f"Unlabelled images skipped: {len(unlabelled)}" + (f" ({', '.join(unlabelled[:5])}{' …' if len(unlabelled) > 5 else ''})" if unlabelled else ""),
      f"Multi-part bees (same group_id): {multipart}", "",
      "## Overlaps (policy rule 6)", "",
      f"- Overlapping bee pairs: {n_pairs}, of which {n_small} share < 5 % of the smaller mask; {reassigned} px reassigned to the closer bee centre.",
      f"- Pairs above {REVIEW_OVERLAP:.0%} of the smaller mask, for review in X-AnyLabeling ({len(overlaps_big)}):", ""]
R += [f"  - `{f}` shapes {i} + {j} (0-based order in the JSON), around x={x}, y={y}: {px} px = {fr:.0%}" for f, i, j, px, fr, x, y in overlaps_big] or ["  - none"]
R += ["", "## Opening (decision 40)", "",
      f"- Pixels changed per bee mask: median {np.median(ch)*100:.1f} %, p95 {np.percentile(ch, 95)*100:.1f} %, max {ch.max()*100:.1f} % (n = {len(changed)}).",
      f"- Masks split into more parts by the opening: {split_by_open}. Masks the opening would have deleted (kept unopened): {len(notes)}."]
R += [f"  - `{f}` shapes {i}: {n}" for f, i, n in notes]
R += ["", "## Self-check", "",
      f"- YOLO polygon re-drawn at full resolution vs. mask, IoU: min {rt.min():.3f}, mean {rt.mean():.4f} (n = {len(roundtrip)}).",
      "- Test images are not copied to the YOLO folder (decision 34)."]
print("\n".join(R))
if rt.min() < 0.9:
    sys.exit("Stopped: a YOLO polygon differs from its mask (IoU < 0.9). Nothing more written.")

if not a.dry_run:
    (OUT / "coco").mkdir(parents=True)
    for s, c in coco.items():
        (OUT / "coco" / f"{s}.json").write_text(json.dumps(c))
    for s, items in yolo.items():
        (OUT / "yolo/images" / s).mkdir(parents=True); (OUT / "yolo/labels" / s).mkdir(parents=True)
        for out_img, lines, fname in items:
            cv2.imwrite(str(OUT / "yolo/images" / s / fname), out_img)
            (OUT / "yolo/labels" / s / fname).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    names = "names:\n  0: bee\n" + ("  1: bee_crowd\n" if a.crowd == "class" else "")
    (OUT / "yolo/data.yaml").write_text(f"# {name}: train + val only (decision 34). Paths relative to this file.\n"
                                        f"train: images/train\nval: images/val\n{names}")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(R) + "\n")
    print(f"\nWrote {OUT.relative_to(ROOT)}/ and {REPORT.relative_to(ROOT)}")
