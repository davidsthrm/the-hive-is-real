"""Phase 4 renderer v1 (debug): draw saved tracks on the video, for reviewing the tracker by eye.

Run:  .venv/bin/python scripts/34_render.py --tracks data/tracks/V1_rec2123_seq063-065/y26s_l12_n40_s0__bytetrack_b1s
      .venv/bin/python scripts/34_render.py --tracks <folder> --start 10 --end 40          seconds 10-40 of the clip
      .venv/bin/python scripts/34_render.py --tracks <folder> --stays <folder>/stays.csv   plus stay ids/durations (later)
Input:  <tracks>/tracks.csv.gz + meta.json (scripts/32_track.py), the detection cache it names (masks, scripts/31_detect_video.py),
        data/raw/videos/rec<REC>_seq<IDX>.mp4, config/roi.json
Output: reports/tracking/render_v1/<span>__<tracks name>[_<start>-<end>s].mp4  (git-ignored: dataset pixels stay local)

What is drawn: the labelling strip of every frame; ROI v1 (dashed blue); every tracked detection as its mask outline (or box, --draw) in
a colour fixed per track id (a colour change on the same bee = a new track id, i.e. an ID switch), the id, and the mask centroid (filled = on the board, ring = off the board); top left the
clip time, sequence and frame. Nothing is computed here: re-rendering never re-runs the detector or the tracker.

Why this way: the renderer is our interpretability tool (lecture S.48): ID switches, lost tracks next to crowds and
flicker at the ROI border are seen in seconds, which no summary number shows.
"""
import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEQ_FRAMES = 1800
STRIP = {2123: (700, 1100), 2125: (680, 1120)}

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--tracks", type=Path, required=True, help="output folder of scripts/32_track.py")
ap.add_argument("--start", type=float, default=0, help="start, seconds into the clip (default 0)")
ap.add_argument("--end", type=float, help="end, seconds into the clip (default: clip end)")
ap.add_argument("--scale", type=float, default=1.0, help="output scale (default 1.0 = 1080 x 400)")
ap.add_argument("--draw", choices=["masks", "boxes", "both"], default="masks", help="what to draw per bee (default masks)")
a = ap.parse_args()

rel = lambda p: str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
T = a.tracks if a.tracks.is_absolute() else ROOT / a.tracks
meta = json.loads((T / "meta.json").read_text())
rec, seqs, fps = meta["rec"], meta["seqs"], meta["fps"]
f0 = int(round(a.start * fps))
f1 = min(meta["frames"], int(round(a.end * fps)) if a.end else meta["frames"])
if not 0 <= f0 < f1:
    sys.exit(f"Stopped: empty frame range {f0}-{f1}")
part = ("" if (f0 == 0 and f1 == meta["frames"]) else f"_{a.start:g}-{(f1 / fps):.0f}s") + ("" if a.draw == "masks" else f"_{a.draw}")
OUT = ROOT / "reports/tracking/render_v1" / f"{meta['span']}__{T.name}{part}.mp4"

import cv2  # noqa: E402
from pycocotools import mask as M  # noqa: E402

by_frame = defaultdict(list)
with gzip.open(T / "tracks.csv.gz", "rt") as fh:
    for r in csv.DictReader(fh):
        g = int(r["frame"])
        if f0 <= g < f1:
            by_frame[g].append((int(r["track_id"]), int(r["det"]), float(r["cx"]), float(r["cy"]), int(r["on_board"])))
y0, y1 = STRIP[rec]
roi = np.array(json.loads((ROOT / "config/roi.json").read_text())["recordings"][str(rec)]["polygon"], np.int32) - [0, y0]
det_dir = ROOT / meta["detections"]


def colour(tid):
    h = (tid * 47) % 180
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def dashed(img, pts, col):
    for p, q in zip(pts, np.roll(pts, -1, 0)):
        n = max(int(np.hypot(*(q - p)) // 12), 1)
        for k in range(0, n, 2):
            a_, b_ = p + (q - p) * k / n, p + (q - p) * min(k + 1, n) / n
            cv2.line(img, tuple(int(v) for v in a_), tuple(int(v) for v in b_), col, 2, cv2.LINE_AA)


OUT.parent.mkdir(parents=True, exist_ok=True)
W, H = int(1080 * a.scale), int((y1 - y0) * a.scale)
vw = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
for i, s in enumerate(seqs):
    lo, hi = max(f0 - i * SEQ_FRAMES, 0), min(f1 - i * SEQ_FRAMES, SEQ_FRAMES)
    if lo >= hi:
        continue
    cap = cv2.VideoCapture(str(ROOT / f"data/raw/videos/rec{rec}_seq{s:03d}.mp4"))
    cache = {}
    with gzip.open(det_dir / f"rec{rec}_seq{s:03d}.jsonl.gz", "rt") as fh:
        for line in fh:
            d = json.loads(line)
            if lo <= d["f"] < hi:
                cache[d["f"]] = d["dets"]
    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    for k in range(lo, hi):
        ok, frame = cap.read()
        if not ok:
            sys.exit(f"Stopped: could not decode frame {k} of seq {s}")
        img = frame[y0:y1].copy()
        dashed(img, roi.astype(float), (255, 160, 40))
        g = i * SEQ_FRAMES + k
        for tid, det, cx, cy, on in by_frame.get(g, []):
            col = colour(tid)
            if a.draw in ("masks", "both"):
                m = M.decode({"size": [y1 - y0, 1080], "counts": cache[k][det][9]})
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cs, -1, col, 1, cv2.LINE_AA)
            if a.draw in ("boxes", "both"):
                bx = cache[k][det]
                cv2.rectangle(img, (int(bx[0]), int(bx[1] - y0)), (int(bx[2]), int(bx[3] - y0)), col, 1, cv2.LINE_AA)
            c = (int(cx), int(cy - y0))
            cv2.circle(img, c, 4, col, -1 if on else 1, cv2.LINE_AA)
            cv2.putText(img, str(tid), (c[0] + 5, c[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, str(tid), (c[0] + 5, c[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
        label = f"{g / fps:6.2f} s  seq {s:03d} f {k:4d}  tracks {len(by_frame.get(g, []))}"
        cv2.rectangle(img, (0, 0), (360, 26), (20, 20, 20), -1)
        cv2.putText(img, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(cv2.resize(img, (W, H)) if a.scale != 1 else img)
    cap.release()
vw.release()
print(f"Wrote {rel(OUT)} ({f1 - f0} frames)")
