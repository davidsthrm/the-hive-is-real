"""Phase 3 step 2: check the hand labels and draw review sheets for everything that looks suspicious.

Run:  python scripts/21_check_labels.py --rounds 2 --name label_check_round2      current labels (data/labelling_v1.2)
      python scripts/21_check_labels.py --labels data/archive/labelling_v1.1 --rounds 1   (the round-1 check of 10.11., report label_check.md)
Input:  <--labels>/round<N>/*.json + .png (only read; default data/labelling_v1.2), splits/split_v1.json
Output: reports/dataset/labels/<name>/review_overlaps_<k>.png   one tile per flagged pair (local only, git-ignored)
        reports/dataset/labels/<name>/review_small.png          bees shorter than 1/3 of a bee (policy rule 3)
        reports/dataset/labels/<name>.md                        numbers and the list to work through (safe for Git); never
                                                        overwritten, because David writes his verdicts into it

What is flagged and why:
- Overlap > 20 % of the smaller mask (policy rule 6): could be one bee labelled twice, a SAM mask that leaked into the
  neighbour, or two touching bees (then nothing to do: the converter gives shared pixels to the closer bee centre).
- Near-duplicates (IoU > 0.6): almost certainly one bee labelled twice.
- Bees shorter than 1/3 of a bee (rule 3: about 15 px in 2123, 20 px in 2125, measured along the mask's long side).
- Frames with unusually few or many bees for their split.
The tiles show the original polygons (A cyan, B magenta, the rest thin grey), zoomed, with file, shape numbers and
position, so each case can be found in X-AnyLabeling. Shape numbers count from 1 in the order of the JSON file.
"""
import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
from tuersteher import style
from tuersteher.labels import load_instances, overlap_pairs

ROOT = Path(__file__).resolve().parents[1]
MIN_LEN = {2123: 15, 2125: 20}     # policy rule 3, px along the body
OVERLAP, DUPLICATE = 0.20, 0.60
TILE, PER_SHEET = 320, 12

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--rounds", nargs="+", type=int, help="rounds to check (default: every round folder with label files)")
ap.add_argument("--labels", type=Path, default=ROOT / "data/labelling_v1.2", help="root of round<N>/ label folders (default data/labelling_v1.2)")
ap.add_argument("--name", default="label_check", help="report name under reports/dataset/labels/ (default label_check)")
a = ap.parse_args()
LABELLING = a.labels if a.labels.is_absolute() else ROOT / a.labels
OUT, REPORT = ROOT / "reports/dataset/labels" / a.name, ROOT / "reports/dataset/labels" / f"{a.name}.md"
if REPORT.exists():
    sys.exit(f"Stopped: {REPORT.relative_to(ROOT)} exists (it may hold David's verdicts) and is never overwritten. Use --name.")

split = {f["file"]: f for f in json.loads((ROOT / "splits/split_v1.json").read_text())["frames"]}
rounds = a.rounds or sorted(int(p.name[5:]) for p in LABELLING.glob("round*") if p.is_dir() and any(p.glob("*.json")))


def tile(img, polys_ab, polys_rest, title):
    pts = np.vstack(polys_ab)
    x0, y0 = np.maximum(pts.min(0) - 25, 0).astype(int)
    x1, y1 = np.minimum(pts.max(0) + 25, [img.shape[1] - 1, img.shape[0] - 1]).astype(int)
    z = min(6.0, (TILE - 10) / max(x1 - x0, 1), (TILE - 40) / max(y1 - y0, 1))
    crop = cv2.resize(img[y0:y1 + 1, x0:x1 + 1], None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
    to = lambda p: np.round((np.asarray(p) - [x0, y0]) * z).astype(np.int32)
    for p in polys_rest:
        cv2.polylines(crop, [to(p)], True, style.bgr("muted"), 1)
    for p, col in zip(polys_ab, ["sage", "violet"]):           # instance A, instance B (design-system tokens)
        cv2.polylines(crop, [to(p)], True, style.bgr(col), 2)
    t = np.full((TILE, TILE, 3), style.bgr("paper"), np.uint8)
    t[34:34 + crop.shape[0], :crop.shape[1]] = crop[:TILE - 34, :TILE]
    for k, line in enumerate(title):
        style.text(t, line, (4, 1 + 15 * k), size=13, weight=600 if k == 0 else 400, color="ink" if k == 0 else "ink-2")
    return t


def save_sheets(tiles, stem):
    paths = []
    for k in range(0, len(tiles), PER_SHEET):
        sheet = style.grid(tiles[k:k + PER_SHEET], cols=4)
        p = OUT / f"{stem}_{k // PER_SHEET + 1}.png"; cv2.imwrite(str(p), sheet); paths.append(p)
    return paths


rows, ov_tiles, small_tiles, per_frame = [], [], [], []
for rnd in rounds:
    for js in sorted((LABELLING / f"round{rnd}").glob("*.json")):
        png = js.with_suffix(".png"); meta = split[png.name]; rec = meta["rec"]
        d, inst = load_instances(js)
        img = cv2.imread(str(png))
        polys = [np.asarray(s["points"], float) for s in d["shapes"]]
        bees = [i for i in inst if i.label == "bee"]
        per_frame.append((meta["split"], png.stem, len(bees), sum(i.label == "bee_crowd" for i in inst)))
        for i, j, px, f in overlap_pairs(bees):
            if f <= OVERLAP:
                continue
            A, B = bees[i], bees[j]
            iou = px / (A.mask | B.mask).sum()
            kind = "near-duplicate" if iou > DUPLICATE else "overlap"
            ys, xs = np.nonzero(A.mask & B.mask)
            sa, sb = A.shape_ids[0] + 1, B.shape_ids[0] + 1
            n = len(rows) + 1
            rows.append(f"| {n} | {meta['split']} | `{png.stem}` | {sa} + {sb} | x {int(xs.mean())}, y {int(ys.mean())} | {f:.0%} | {kind} | |")
            rest = [polys[k] for k in range(len(polys)) if k not in (A.shape_ids[0], B.shape_ids[0])]
            ov_tiles.append(tile(img, [polys[A.shape_ids[0]], polys[B.shape_ids[0]]], rest,
                                 [f"#{n} {png.stem} ({meta['split']})", f"shapes {sa}+{sb}  x{int(xs.mean())} y{int(ys.mean())}  {f:.0%} {kind}"]))
        for b in bees:
            cs, _ = cv2.findContours(b.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            length = max(cv2.minAreaRect(c)[1][0] for c in cs) if cs else 0
            length = max(length, max(cv2.minAreaRect(c)[1][1] for c in cs) if cs else 0)
            if length < MIN_LEN[rec]:
                k = b.shape_ids[0]
                small_tiles.append(tile(img, [polys[k], polys[k]], [], [f"{png.stem} ({meta['split']})", f"shape {k + 1}: {length:.0f} px long (< {MIN_LEN[rec]})"]))

OUT.mkdir(parents=True, exist_ok=True)
for old in OUT.glob("review_*.png"):
    old.unlink()   # sheets are regenerated output, never source data
ov_paths = save_sheets(ov_tiles, "review_overlaps") if ov_tiles else []
sm_paths = save_sheets(small_tiles, "review_small") if small_tiles else []

R = ["# Label check – rounds " + ", ".join(map(str, rounds)) + f" (labels `{LABELLING.relative_to(ROOT)}`)", "",
     "Written by `scripts/21_check_labels.py`. Review sheets (local only): "
     + ", ".join(f"`{p.relative_to(ROOT)}`" for p in ov_paths + sm_paths) + ".", "",
     f"## Overlaps above {OVERLAP:.0%} of the smaller bee ({len(rows)})", "",
     "Shape numbers count from 1 in JSON order. Fill in the last column: ok (two real bees) / fixed / merged into crowd.", "",
     "| # | split | frame | shapes | position | overlap | kind | your verdict |", "|---|---|---|---|---|---|---|---|"] + rows
R += ["", f"## Bees shorter than 1/3 of a bee (policy rule 3): {len(small_tiles)}", ""]
R += ["## Bees per frame", "", "| split | frames | bees min / median / max | crowd regions per frame (median) |", "|---|---|---|---|"]
for s in ("train", "val", "test"):
    v = [r for r in per_frame if r[0] == s]
    if v:
        b = np.array([r[2] for r in v]); c = np.array([r[3] for r in v])
        R.append(f"| {s} | {len(v)} | {b.min()} / {np.median(b):.0f} / {b.max()} | {np.median(c):.0f} |")
REPORT.write_text("\n".join(R) + "\n")
print("\n".join(R))
