"""Phase 2 step 5: crowding per frame, as a basis for a stratified frame sample.

Run:  python scripts/13_crowding.py [--recs 2123 2125] [--seqs FROM TO]
Output: reports/dataset/split/crowding.csv  (one row per sequence and candidate frame)

Crowding proxy = share of ROI pixels that differ clearly from the sequence's bee-free background
(median of 15 frames of the same sequence, so moving shadows and light are absorbed).
Bees that sit still for the whole 30 s also end up in the background, so this proxy measures
the moving/changing crowd and slightly underestimates lingering bees. Good enough to rank frames.
"""
import argparse, csv, json
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
VID = ROOT / "data/raw/videos"
OUT = ROOT / "reports/dataset/split"
ROI = json.loads((ROOT / "config/roi.json").read_text())["recordings"]
CAND = [300, 900, 1500]   # candidate frames: 5 s, 15 s, 25 s into each sequence (10 s apart)
THR = 25                  # grey-level difference counted as "not background"

ap = argparse.ArgumentParser(); ap.add_argument("--recs", nargs="+", type=int, default=[2123, 2125])
ap.add_argument("--seqs", nargs=2, type=int, default=[0, 999], help="only sequences FROM..TO (inclusive)"); a = ap.parse_args()
lo, hi = a.seqs
OUT.mkdir(parents=True, exist_ok=True)
path = OUT / "crowding.csv"
rows = list(csv.DictReader(open(path))) if path.exists() else []
rows = [r for r in rows if not (int(r["rec"]) in a.recs and lo <= int(r["seq"]) <= hi)]
for rec in a.recs:
    poly = np.array(ROI[str(rec)]["polygon"], np.int32)
    y0, y1 = poly[:, 1].min(), poly[:, 1].max() + 1
    mask = np.zeros((y1 - y0, 1080), np.uint8); cv2.fillPoly(mask, [poly - [0, y0]], 1); m = mask.astype(bool)
    for vp in sorted(VID.glob(f"rec{rec}_seq*.mp4")):
        seq = int(vp.stem.split("seq")[1])
        if not lo <= seq <= hi: continue
        cap = cv2.VideoCapture(str(vp)); fr = {}
        for k in sorted(set(range(60, 1800, 120)) | set(CAND)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, k); ok, f = cap.read()
            if ok: fr[k] = cv2.GaussianBlur(cv2.cvtColor(f[y0:y1], cv2.COLOR_BGR2GRAY), (5, 5), 0)
        cap.release()
        bg = np.median(np.stack([v for k, v in fr.items() if k not in CAND]), axis=0)
        for k in CAND:
            if rec == 2125 and seq == 0 and k < 600: continue   # camera set-up, excluded
            fg = np.abs(fr[k].astype(np.int16) - bg) > THR
            rows.append({"rec": rec, "seq": seq, "frame": k, "crowding": round(float(fg[m].mean()), 4)})
    print(rec, "done")
rows.sort(key=lambda r: (int(r["rec"]), int(r["seq"]), int(r["frame"])))
with open(path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["rec", "seq", "frame", "crowding"]); w.writeheader(); w.writerows(rows)
print(len(rows), "rows ->", path)
