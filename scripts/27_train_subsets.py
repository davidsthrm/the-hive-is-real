"""Phase 3: learning-curve subsets of the train frames as Ultralytics train lists (n10 / n20 / n40).

Run:  python scripts/27_train_subsets.py                         subsets for data/converted/v1.2_round12_img2
      python scripts/27_train_subsets.py --conv <name> --seed 20261116
Input:  data/converted/<conv>/yolo/images/train/*.png, splits/split_v1.json (round and light phase per frame)
Output: data/converted/<conv>/yolo/train_n<k>.txt + data_n<k>.yaml (added next to data.yaml; existing files are never
        overwritten), reports/dataset/labels/subsets_<conv>.md (frame lists, safe for Git: names only)

Why this way:
- n10 = the 10 round-1 train frames, i.e. M1's training set, so the first point of the curve is the known model.
- n20 = n10 + 10 round-2 frames drawn per light phase in proportion to round 2 (6 sunny / 24 even -> 2 + 8), fixed seed:
  nested subsets, so each step only adds data and the curve is not confounded by swapping frames.
- n40 = all train frames. Val stays the same 12 frames for every point.
- Ultralytics reads a txt list for `train:`; lines starting with './' are resolved next to the txt file, labels are
  found by replacing /images/ with /labels/, so no image or label is copied.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--conv", default="v1.2_round12_img2", help="conversion under data/converted/")
ap.add_argument("--seed", type=int, default=20261116, help="seed for the round-2 draw (default 20261116)")
ap.add_argument("--add", type=int, default=10, help="round-2 frames added for the middle point (default 10)")
a = ap.parse_args()

Y = ROOT / "data/converted" / a.conv / "yolo"
split = {f["file"]: f for f in json.loads((ROOT / "splits/split_v1.json").read_text())["frames"]}
train = sorted(p.name for p in (Y / "images/train").glob("*.png"))
r1 = [f for f in train if split[f]["round"] == 1]
r2 = [f for f in train if split[f]["round"] == 2]
if len(r1) != 10 or len(r2) != 30:
    sys.exit(f"Stopped: expected 10 round-1 and 30 round-2 train frames, found {len(r1)} / {len(r2)}")
rng = np.random.default_rng(a.seed)
pick = []
phases = sorted({split[f]["phase"] for f in r2})
quota = {ph: round(a.add * sum(split[f]["phase"] == ph for f in r2) / len(r2)) for ph in phases}
assert sum(quota.values()) == a.add, quota
for ph in phases:
    pool = [f for f in r2 if split[f]["phase"] == ph]
    pick += list(rng.choice(pool, quota[ph], replace=False))
subsets = {"n10": r1, f"n{10 + a.add}": sorted(r1 + pick), "n40": train}
todo = [Y / f"train_{k}.txt" for k in subsets] + [Y / f"data_{k}.yaml" for k in subsets]
if any(p.exists() for p in todo):
    sys.exit(f"Stopped: subset files exist already in {Y.relative_to(ROOT)}; never overwritten")
for k, files in subsets.items():
    (Y / f"train_{k}.txt").write_text("".join(f"./images/train/{f}\n" for f in files))
    (Y / f"data_{k}.yaml").write_text(f"# {a.conv}, learning-curve subset {k} ({len(files)} train frames), scripts/27_train_subsets.py, seed {a.seed}\n"
                                      f"train: train_{k}.txt\nval: images/val\nnames:\n  0: bee\n")
rep = ROOT / f"reports/dataset/labels/subsets_{a.conv}.md"
L = [f"# Learning-curve subsets – {a.conv}", "", f"Written by `scripts/27_train_subsets.py`, seed {a.seed}. Val = the same 12 frames for every subset. "
     f"Round-2 frames added for n{10 + a.add}, per light phase: {quota}.", "",
     "| subset | frames | sunny | even | frames added to the previous subset |", "|---|---|---|---|---|"]
prev = []
for k, files in subsets.items():
    ph = [split[f]["phase"] for f in files]
    L.append(f"| {k} | {len(files)} | {ph.count('sunny')} | {ph.count('even')} | {', '.join(f'`{f[:-4]}`' for f in files if f not in prev)} |")
    prev = files
rep.write_text("\n".join(L) + "\n")
print("\n".join(L))
