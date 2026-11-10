"""Sample frames from downloaded sequences for exploration and later labeling, plus a contact sheet.

Run:  python scripts/03_extract_frames.py                    (all videos in data/raw/videos, 1 frame per second)
      python scripts/03_extract_frames.py --step 30 --videos PATH [PATH ...]
      python scripts/03_extract_frames.py --sheets-only --step 300   (overview of all videos, no PNGs)
Output: data/frames/<video name>/f<index>.png (unless --sheets-only) and reports/phase0/contact_sheets/contact_<video name>.jpg
Also checks each video's frame count, fps and size against the dataset card.

One PNG frame is about 3.5 MB (measured 22.10.2026), so PNG export over many videos needs a lot of disk.
"""

import argparse
import math
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
from tuersteher.data import DATA_DIR, EXPECTED, PROJECT_ROOT, RAW_DIR, probe_video, read_frames

PNG_MB = 3.5        # measured size of one 1080x1920 PNG frame
MAX_PNG_VIDEOS = 5  # above this, PNG export needs --force

ap = argparse.ArgumentParser()
ap.add_argument("--videos", nargs="+", type=Path)
ap.add_argument("--step", type=int, default=60, help="keep every n-th frame (60 = about 1 per second)")
ap.add_argument("--thumb", type=int, default=480, help="thumbnail width in the contact sheet")
ap.add_argument("--sheets-only", action="store_true", help="only write contact sheets, no single PNG frames")
ap.add_argument("--force", action="store_true", help=f"allow PNG export for more than {MAX_PNG_VIDEOS} videos")
args = ap.parse_args()

videos = args.videos or sorted((RAW_DIR / "videos").glob("*.mp4"))
if not videos:
    raise SystemExit("No videos found. Run 02_download_sequences.py first or pass --videos.")

if not args.sheets_only and len(videos) > MAX_PNG_VIDEOS and not args.force:
    n_png = len(videos) * math.ceil(EXPECTED["n_frames"] / args.step)
    raise SystemExit(
        f"Stopped: PNG export for {len(videos)} videos would write about {n_png} frames "
        f"(~{n_png * PNG_MB / 1000:.1f} GB).\n"
        f"For an overview use --sheets-only. To export PNGs anyway, add --force."
    )

for vp in videos:
    info = probe_video(vp)
    flag = "OK" if (info["n_frames"], round(info["fps"], 2)) == (EXPECTED["n_frames"], EXPECTED["fps"]) else "CHECK"
    print(f"[{flag}] {vp.name}: {info}")

    out_dir = DATA_DIR / "frames" / vp.stem
    if not args.sheets_only:
        out_dir.mkdir(parents=True, exist_ok=True)
    thumbs = []
    for i, img in read_frames(vp, list(range(0, info["n_frames"], args.step))):
        if not args.sheets_only:
            cv2.imwrite(str(out_dir / f"f{i:04d}.png"), img)
        h, w = img.shape[:2]
        t = cv2.resize(img, (args.thumb, int(h * args.thumb / w)))
        cv2.putText(t, f"{vp.stem}  f{i}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        thumbs.append(t)

    n_kept = len(thumbs)
    cols = 4
    while len(thumbs) % cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    sheet = np.vstack([np.hstack(thumbs[r:r + cols]) for r in range(0, len(thumbs), cols)])
    sheet_path = PROJECT_ROOT / "reports" / "phase0" / "contact_sheets" / f"contact_{vp.stem}.jpg"
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(sheet_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if args.sheets_only:
        print(f"   contact sheet ({n_kept} frames) -> {sheet_path}")
    else:
        print(f"   {len(list(out_dir.glob('*.png')))} frames -> {out_dir}, contact sheet -> {sheet_path}")
