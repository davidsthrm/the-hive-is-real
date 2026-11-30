"""Phase 2 step 5: find 60-s windows with lingering bees (candidates for tracking ground truth).

Run:  python scripts/14_lingering_windows.py --rec 2123 --windows 67 68 69 70
      python scripts/14_lingering_windows.py --rec 2125 --windows 1 3 5 7 9 11 15 17 19
      (each number = first of two consecutive sequences = one 60-s window)
Output: reports/dataset/split/lingering_<rec>.csv

Measure: the ROI is split into cells of about half a bee; a cell is occupied in a sample when more than 25 %
of its pixels differ from the long-term empty-board background. For each cell the longest run of consecutive
occupied samples (30 samples, every 2 s) is measured. Reported: cells occupied for at least 30 s and for the full 60 s.
(A first, pixel-exact version found almost nothing: lingering bees still shift by a few pixels.)
Long-term background: 2123 = median of seq 040-085 (even light); 2125 = separate medians before and after the
camera shift at seq 014. Only meaningful with stable light, so the sunny phase of 2123 is not measured.
"""
import argparse, csv, json
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
VID = ROOT / "data/raw/videos"; OUT = ROOT / "reports/dataset/split"
ROI = json.loads((ROOT / "config/roi.json").read_text())["recordings"]
BEE_PX = {2123: 640, 2125: 1700}
CELL = {2123: 18, 2125: 30}   # about half a bee length
ap = argparse.ArgumentParser(); ap.add_argument("--rec", type=int, required=True)
ap.add_argument("--windows", nargs="+", type=int, required=True); a = ap.parse_args()
poly = np.array(ROI[str(a.rec)]["polygon"], np.int32); y0, y1 = poly[:, 1].min(), poly[:, 1].max() + 1
m = np.zeros((y1 - y0, 1080), np.uint8); cv2.fillPoly(m, [poly - [0, y0]], 1); m = m.astype(bool)

def grab(seq, frames):
    cap = cv2.VideoCapture(str(VID / f"rec{a.rec}_seq{seq:03d}.mp4")); out = []
    for k in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, k); ok, f = cap.read()
        if ok: out.append(cv2.GaussianBlur(cv2.cvtColor(f[y0:y1], cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.int16))
    cap.release(); return out

def background(seqs):
    return np.median(np.stack([g for s in seqs for g in grab(s, [0, 600, 1200])]), axis=0)

if a.rec == 2123:
    bgs = {"all": background(range(40, 86, 5))}
else:
    bgs = {"pre": background([2, 4, 6, 8, 10, 12]), "post": background([15, 17, 19, 20])}
rows = []
for w in a.windows:
    frames = grab(w, range(0, 1800, 120)) + grab(w + 1, range(0, 1800, 120))
    bg = bgs["all"] if a.rec == 2123 else (bgs["post"] if w >= 14 else bgs["pre"])
    fg = np.stack([np.abs(f - bg) > 25 for f in frames])
    # cells of about half a bee; a cell is occupied when > 25 % of its ROI pixels are foreground
    c = CELL[a.rec]; hh, ww = (fg.shape[1] // c) * c, (fg.shape[2] // c) * c
    occ = (fg[:, :hh, :ww] & m[:hh, :ww]).reshape(len(frames), hh // c, c, ww // c, c).mean((2, 4))
    inroi = m[:hh, :ww].reshape(hh // c, c, ww // c, c).mean((1, 3)) > 0.5
    occ = (occ > 0.25) & inroi
    run = np.zeros(occ.shape[1:], int); best = np.zeros_like(run)
    for t in range(len(frames)):
        run = np.where(occ[t], run + 1, 0); best = np.maximum(best, run)
    sec = best * 2  # one sample every 2 s
    rows.append({"rec": a.rec, "window": f"seq{w:03d}-{w + 1:03d}", "n_frames": len(frames),
                 "cells_in_roi": int(inroi.sum()), "cells_occupied_30s": int((sec >= 30).sum()),
                 "cells_occupied_60s": int((sec >= 60).sum()), "median_occupied_share": round(float(occ.mean(0)[inroi].mean()), 3)})
    print(rows[-1])
with open(OUT / f"lingering_{a.rec}.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
