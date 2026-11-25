"""Phase 3 step 4: non-learning baseline - background subtraction + blob splitting (lecture S.30).

Run:  python scripts/23_baseline.py                         val frames, tuned variant
      python scripts/23_baseline.py --variant naive         plain grey difference + connected components
      python scripts/23_baseline.py --split train
      then:  python scripts/22_eval_masks.py --pred data/predictions/baseline_val.json --out reports/detector/baseline/eval
Input:  data/converted/<gt>/coco/<split>.json   only the list of labelled frames is read, no labels
        data/raw/videos/rec<REC>_seq<SEQ>.mp4, config/roi.json
Output: data/predictions/baseline[_naive]_<split>.json   masks + scores (format: src/tuersteher/scoring.py);
        derived from dataset frames, so it stays in data/ (git-ignored). Existing files are never overwritten.

How it works (no training, every value below was set by hand on the 10 train frames of recording 2123):
1. Background = per-pixel median of 60 frames spread over the same 30 s sequence (the scored frame left out).
   Bees that move are gone in the median; the board, the pole and slow shadows stay.
2. naive: |grey frame - grey background| > 25, small clean-up, every connected blob = one bee.
3. tuned: difference = "brighter than the background" + 2.5 x "more yellow than the background" (Lab colour
   space). Shadows are darker, so they drop out; bees are brighter and more yellow than the wood.
   Blobs of touching bees are split twice: at their necks (watershed on the distance to the blob edge) and,
   if a part is still larger than 1.7 typical bees, into area / 600 px pieces (k-means on pixel positions).
   Each piece is filled to its convex hull (bee masks are convex).
4. Confidence = (area close to a typical bee) x (contrast to the background) x (how convex the piece was).

Why this way: the lecture asks for a simple non-learning solution before any model (S.30); it is the number
the trained detector has to beat. Two variants, because the naive one shows what 15 lines of standard code
give and the tuned one shows how far hand-set rules go. Known built-in weakness: a bee that sits still for the
whole sequence is part of the background and is never found - exactly the lingering bees this project is about.
Recording 2125 has other bee sizes and another board; its values are not set (they must not be tuned there).
--bee-scale (24.11., David: baseline on the 2125 test frames too) converts only the pixel sizes to the recording's bee
length from config/roi.json (half a bee: 20 px in 2123, 30 px in 2125, measured in Phase 2; the rule the tracker uses,
decision 83): lengths x 1.5 (sigma, peak window, peak height), areas x 2.25 (hole, smallest blob, typical bee). Colour
and contrast thresholds stay as set on 2123, as the detector stays as trained on 2123: nothing is tuned on 2125, so the
2123 -> 2125 gap of the baseline is a fair transfer test next to the detector's.
"""
import argparse
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
from tuersteher.data import read_frames
from tuersteher.scoring import STRIP, pred_record, roi_in_strip

ROOT = Path(__file__).resolve().parents[1]
BG_FRAMES = list(range(0, 1800, 30))     # 60 frames, 0.5 s apart
P = {"yellow": 2.5, "thr": 16, "hole": 150, "area_min": 200, "area_bee": 600, "split_from": 1.7,
     "peak_window": 19, "peak_min": 4, "sigma": 1.5, "area_spread": 0.5,     # tuned variant
     "naive_thr": 25}
P_2123 = dict(P)
HALF_BEE = {2123: 20, 2125: 30}            # config/roi.json "front": half a bee length per recording (Phase 2)


def params_for(rec, bee_scale):
    """The 2123 values; with bee scale, pixel lengths x k and areas x k^2 for the recording's bee size (k = 1 in 2123)."""
    q = dict(P_2123)
    if bee_scale:
        k = HALF_BEE[rec] / HALF_BEE[2123]
        q.update(hole=P_2123["hole"] * k * k, area_min=P_2123["area_min"] * k * k, area_bee=P_2123["area_bee"] * k * k,
                 sigma=P_2123["sigma"] * k, peak_min=P_2123["peak_min"] * k,
                 peak_window=int(round(P_2123["peak_window"] * k)) // 2 * 2 + 1)        # odd window
    return q

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--split", choices=["train", "val", "test"], default="val", help="labelled frames to predict (default val)")
ap.add_argument("--variant", choices=["tuned", "naive"], default="tuned", help="tuned (default) or naive")
ap.add_argument("--gt", default="v1.2_round12_img2", help="folder under data/converted/ that lists the frames")
ap.add_argument("--name", help="output name (default baseline or baseline_naive)")
ap.add_argument("--rec", type=int, choices=[2123, 2125], help="only the frames of this recording (2125 needs --bee-scale)")
ap.add_argument("--bee-scale", action="store_true", help="convert the pixel sizes to each recording's bee length (needed for "
                "2125; no effect in 2123)")
ap.add_argument("--final-test", action="store_true", help="confirm the one-time test run at the end of Phase 4")
a = ap.parse_args()

if a.split == "test" and not a.final_test:
    sys.exit("Stopped: test frames are predicted once, at the end of Phase 4 (decisions 27, 34). That run needs --final-test.")
if a.split == "test":                                     # the freeze must exist; the access is logged (testgate)
    from tuersteher import testgate
    testgate.require("23_baseline.py", f"variant {a.variant} rec {a.rec}")
name = a.name or ("baseline" if a.variant == "tuned" else "baseline_naive")
OUT = ROOT / "data/predictions" / f"{name}_{a.split}.json"
if OUT.exists():
    sys.exit(f"Stopped: {OUT.relative_to(ROOT)} exists and is never overwritten. Use --name for a new file.")
images = json.loads((ROOT / "data/converted" / a.gt / "coco" / f"{a.split}.json").read_text())["images"]
if a.rec:                                                 # e.g. the test split: the baseline is defined for 2123 only
    images = [im for im in images if im["rec"] == a.rec]
if any(im["rec"] != 2123 for im in images) and not a.bee_scale:
    sys.exit("Stopped: the baseline's sizes are set for recording 2123; other recordings need --bee-scale (docs/open-questions.md).")


def difference(frame, bg):
    """Tuned: how much brighter and more yellow than the background each pixel is (shadows give 0)."""
    f, b = (cv2.cvtColor(cv2.GaussianBlur(x, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32) for x in (frame, bg))
    d = np.maximum(f[..., 0] - b[..., 0], 0) + P["yellow"] * np.maximum(f[..., 2] - b[..., 2], 0)
    return cv2.GaussianBlur(d, (0, 0), P["sigma"])


def fill_holes(fg):
    n, lab, st, _ = cv2.connectedComponentsWithStats((fg == 0).astype(np.uint8), connectivity=4)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] <= P["hole"]:
            fg[lab == i] = 1
    return fg


def split_at_necks(blob):
    """Watershed: one seed per local maximum of the distance to the blob edge, grown from the highest level down."""
    dist = cv2.distanceTransform(cv2.copyMakeBorder(blob, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
    sm = cv2.GaussianBlur(dist, (0, 0), P["sigma"]) * blob
    k = P["peak_window"]
    peak = (sm == cv2.dilate(sm, np.ones((k, k), np.uint8))) & (sm >= P["peak_min"]) & (blob > 0)
    n, pl, _, pc = cv2.connectedComponentsWithStats(peak.astype(np.uint8))
    if n - 1 < 2:
        return [blob]
    seeds = []
    for i in range(1, n):                                   # one pixel per plateau: the one nearest to its centre
        ys, xs = np.nonzero(pl == i); j = np.argmin((xs - pc[i][0]) ** 2 + (ys - pc[i][1]) ** 2)
        seeds.append((float(sm[ys[j], xs[j]]), xs[j], ys[j]))
    lab = np.zeros(blob.shape, np.float32)
    for i, (_, x, y) in enumerate(sorted(seeds, key=lambda s: -s[0])):
        lab[y, x] = i + 1
    for level in range(int(dist.max()), -1, -1):
        region = (dist >= level) & (blob > 0)
        while True:
            grown = cv2.dilate(lab, np.ones((3, 3), np.uint8)); new = (lab == 0) & region & (grown > 0)
            if not new.any():
                break
            lab[new] = grown[new]
    return [(lab == i).astype(np.uint8) for i in range(1, n) if (lab == i).any()]


def split_by_area(part):
    """A part still larger than 1.7 bees is cut into area / 600 px pieces (k-means on pixel positions)."""
    area = int(part.sum())
    if area < P["split_from"] * P["area_bee"]:
        return [part]
    ys, xs = np.nonzero(part)
    n = max(round(area / P["area_bee"]), 2)
    cv2.setRNGSeed(0)
    _, lab, _ = cv2.kmeans(np.column_stack([xs, ys]).astype(np.float32), n, None,
                           (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    out = []
    for k in range(n):
        m = np.zeros_like(part); m[ys[lab[:, 0] == k], xs[lab[:, 0] == k]] = 1
        if m.any():
            out.append(m)
    return out


def hull(points_mask):
    ys, xs = np.nonzero(points_mask)
    return cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))


def detect_tuned(frame, bg, roi):
    """-> list of (bool mask, score)."""
    h, w = roi.shape
    d = difference(frame, bg)
    fg = fill_holes(((d > P["thr"]) & (roi > 0)).astype(np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    label, pieces = np.zeros((h, w), np.int32), []           # label map keeps the instances disjoint
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if area < P["area_min"]:
            continue
        blob = (lab[y:y + bh, x:x + bw] == i).astype(np.uint8)
        for m in [q for part in split_at_necks(blob) for q in split_by_area(part)]:
            if int(m.sum()) >= P["area_min"]:
                pieces.append((x, y, bw, bh, m)); label[y:y + bh, x:x + bw][m > 0] = len(pieces)
    box = lambda x, y, bw, bh: (max(x - 6, 0), max(y - 6, 0), min(x + bw + 6, w), min(y + bh + 6, h))
    for k, (x, y, bw, bh, m) in enumerate(pieces, 1):        # fill each piece to its convex hull, free pixels only
        x0, y0, x1, y1 = box(x, y, bw, bh)
        reg = label[y0:y1, x0:x1]; filled = np.zeros(reg.shape, np.uint8)
        cv2.fillConvexPoly(filled, hull(reg == k), 1)
        reg[(filled > 0) & (reg == 0)] = k
    out = []
    for k, (x, y, bw, bh, m) in enumerate(pieces, 1):
        x0, y0, x1, y1 = box(x, y, bw, bh)
        sel = label[y0:y1, x0:x1] == k
        typical = np.exp(-0.5 * (np.log(sel.sum() / P["area_bee"]) / P["area_spread"]) ** 2)
        contrast = min(float(d[y0:y1, x0:x1][sel].mean()) / (4 * P["thr"]), 1.0)
        convex = min(float(m.sum()) / max(cv2.contourArea(hull(m)), 1.0), 1.0)
        out.append((label == k, float(typical * contrast * convex)))
    return out


def detect_naive(frame, bg, roi):
    grey = lambda x: cv2.cvtColor(cv2.GaussianBlur(x, (5, 5), 0), cv2.COLOR_BGR2GRAY)
    d = cv2.absdiff(grey(frame), grey(bg))
    fg = (d > P["naive_thr"]).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    return [(lab == i, float(d[lab == i].mean()) / 255) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= P["area_min"]]


preds = []
for rec, seq in sorted({(im["rec"], im["seq"]) for im in images}):
    wanted = [im for im in images if (im["rec"], im["seq"]) == (rec, seq)]
    y0, y1 = STRIP[rec]
    P = params_for(rec, a.bee_scale)                      # the functions above read the module-level P
    video = ROOT / f"data/raw/videos/rec{rec}_seq{seq:03d}.mp4"
    strips = {i: f[y0:y1] for i, f in read_frames(video, BG_FRAMES + [im["frame"] for im in wanted])}
    roi = np.zeros((y1 - y0, strips[0].shape[1]), np.uint8)
    cv2.fillPoly(roi, [np.round(roi_in_strip(rec)).astype(np.int32)], 1)
    for im in wanted:
        bg = np.median(np.stack([strips[i] for i in BG_FRAMES if i != im["frame"]]), axis=0).astype(np.uint8)
        dets = (detect_tuned if a.variant == "tuned" else detect_naive)(strips[im["frame"]], bg, roi)
        preds += [pred_record(im["file_name"], m, s) for m, s in dets if m.any()]
        print(f"{im['file_name']}: {len(dets)} detections")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({"info": {"model": name, "variant": a.variant, "script": "scripts/23_baseline.py", "params": P_2123,
                                    "bee_scale": a.bee_scale, "params_per_rec": {r: params_for(r, a.bee_scale) for r in sorted({im["rec"] for im in images})},
                                    "background_frames": len(BG_FRAMES)}, "predictions": preds}))
print(f"\nWrote {OUT.relative_to(ROOT)} ({len(preds)} detections on {len(images)} frames)")
