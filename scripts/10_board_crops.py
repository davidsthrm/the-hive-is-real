"""Phase 2 step 1: full-resolution landing-board crops, contact sheets and short strip clips.

Run:  python scripts/10_board_crops.py
Output (reports/phase2/, images git-ignored because they are dataset excerpts):
  crops/rec<r>_seq<s>.jpg        one full-resolution board crop per sequence (middle frame, f900)
  sheet_<rec>_<phase>.jpg        contact sheets per recording and light phase (crops at 50 %)
  clip_<name>.mp4                three 10-s strip clips at full resolution
  crops_index.csv                which frame each crop comes from

The strip below is a generous VIEWING strip (board plus some margin), not the ROI.
The ROI is decided in step 2.
"""
import csv
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VID = ROOT / "data/raw/videos"
OUT = ROOT / "reports/phase2"

# y range (top, bottom) in full-resolution pixels, read off a gridded reference frame (05.11.)
STRIP = {2123: (700, 1100), 2125: (680, 1120)}
FRAME = 900  # middle of each 1800-frame sequence; also safely after the 2125 seq000 set-up (frames 0-600)

# light phases from the exploration report (22.10.)
def phase(rec, seq):
    if rec == 2125:
        return "2125_overcast"
    return "2123_sunny" if seq <= 35 else "2123_even"

# 10-s clips: (name, rec, seq, start second within the sequence)
CLIPS = [("2123_sunny_seq020", 2123, 20, 10), ("2123_even_seq060", 2123, 60, 10), ("2125_seq010", 2125, 10, 10)]


def label(img, text):
    cv2.putText(img, text, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
    cv2.putText(img, text, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return img


def main():
    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    rows, sheets = [], {}
    for vp in sorted(VID.glob("rec*_seq*.mp4")):
        rec, seq = int(vp.stem[3:7]), int(vp.stem.split("seq")[1])
        cap = cv2.VideoCapture(str(vp))
        cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME)
        ok, f = cap.read()
        cap.release()
        if not ok:
            print("could not read", vp.name)
            continue
        y0, y1 = STRIP[rec]
        crop = f[y0:y1].copy()
        cv2.imwrite(str(OUT / "crops" / f"{vp.stem}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 93])
        t_s = FRAME / 59.94
        rows.append({"sequence_id": vp.stem, "rec": rec, "seq": seq, "phase": phase(rec, seq),
                     "frame": FRAME, "t_in_seq_s": round(t_s, 2), "y0": y0, "y1": y1})
        small = cv2.resize(crop, (crop.shape[1] // 2, crop.shape[0] // 2), interpolation=cv2.INTER_AREA)
        sheets.setdefault(phase(rec, seq), []).append(label(small, f"{vp.stem} f{FRAME}"))

    with open(OUT / "crops_index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cols = 3
    for name, tiles in sheets.items():
        h = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0] + 6, 0, 6, cv2.BORDER_CONSTANT, value=(40, 40, 40)) for t in tiles]
        while len(tiles) % cols:
            tiles.append(np.full_like(tiles[0], 40))
        sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        cv2.imwrite(str(OUT / f"sheet_{name}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"sheet_{name}.jpg: {len(sheets[name])} crops, {sheet.shape[1]}x{sheet.shape[0]}")

    for name, rec, seq, start in CLIPS:
        y0, y1 = STRIP[rec]
        src = VID / f"rec{rec}_seq{seq:03d}.mp4"
        dst = OUT / f"clip_{name}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start), "-i", str(src), "-t", "10",
                        "-vf", f"crop=1080:{y1 - y0}:0:{y0}", "-an", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], check=True)
        print(dst.name)


if __name__ == "__main__":
    main()
