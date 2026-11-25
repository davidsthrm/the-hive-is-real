"""Phase 2 step 5 (extended in Phase 3): export the labelling images of split v1 from the videos.

Run:  python scripts/16_export_labelling_images.py                          first export next to the labels (05.11.)
      python scripts/16_export_labelling_images.py --out data/images_v2     re-export into a new folder (10.11.)
Output: <out>/round1/<file>.png, <out>/round2/<file>.png (git-ignored, dataset excerpts); default out = data/labelling
        with --out: <out>/manifest.json (decoder, versions, sha256 per image) and reports/dataset/labels/reexport_check.md
PNG (lossless) instead of JPEG, so the model trains on the same pixels it later sees in the decoded video.
Default mode only: labels from the tool test (reports/archive/dataset/tooltest/images/*.json, same strip, same frame 900) are
copied next to their new image, with imagePath updated. Existing files are never overwritten.

Why the re-export (decision 53): the PNGs of 05.11. turned out to differ slightly in colour from every decode of the
same frames today (mean 1.5 grey levels, a systematic shift: blue +1.5, red -2.1), while today's decode equals the
Phase-0 frames of 22.10. bit for bit. The pipeline decodes video with OpenCV in Phases 4-5, so training, validation and
test images must come from that same decoder. The labels are polygons and stay valid: same frame, same geometry.
With --out, every image is decoded twice (by seeking and by reading from the start) and must come out identical,
and the old image next to the labels is compared with the new one (numbers only in the report).
"""
import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STRIP = {2123: (700, 1100), 2125: (680, 1120)}
OLD = ROOT / "reports/archive/dataset/tooltest/images"
LABELLING = ROOT / "data/labelling"

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", type=Path, default=LABELLING, help="root folder for round<N>/ (default data/labelling = first export)")
a = ap.parse_args()
out_root = a.out if a.out.is_absolute() else ROOT / a.out
reexport = out_root.resolve() != LABELLING.resolve()
if reexport and out_root.exists():
    sys.exit(f"Stopped: {out_root.relative_to(ROOT)} exists and is never overwritten. Choose a new --out folder.")

split = json.loads((ROOT / "splits/split_v1.json").read_text())


def decode_seek(video: Path, frame: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame); ok, f = cap.read(); cap.release()
    assert ok, (video, frame)
    return f


def decode_from_start(video: Path, frame: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    for _ in range(frame + 1):
        ok, f = cap.read(); assert ok, (video, frame)
    cap.release()
    return f


n_img = n_lab = 0
rows, manifest = [], {}
for r in split["frames"]:
    out = out_root / f"round{r['round']}"; out.mkdir(parents=True, exist_ok=True)
    png = out / r["file"]
    video = ROOT / f"data/raw/videos/rec{r['rec']}_seq{r['seq']:03d}.mp4"
    y0, y1 = STRIP[r["rec"]]
    if not png.exists():
        f = decode_seek(video, r["frame"])[y0:y1]
        if reexport and not np.array_equal(f, decode_from_start(video, r["frame"])[y0:y1]):
            sys.exit(f"Stopped: {r['file']} decodes differently when seeking and when reading from the start.")
        cv2.imwrite(str(png), f); n_img += 1
        if not np.array_equal(cv2.imread(str(png)), f):
            sys.exit(f"Stopped: {png.name} does not read back identically.")
    if reexport:
        manifest[f"round{r['round']}/{r['file']}"] = hashlib.sha256(png.read_bytes()).hexdigest()
        first = LABELLING / f"round{r['round']}" / r["file"]
        if first.exists():
            d = cv2.imread(str(png)).astype(int) - cv2.imread(str(first)).astype(int)
            rows.append((r["split"], r["rec"], r["file"], np.abs(d).mean(), np.abs(d).max(), *[d[..., c].mean() for c in range(3)]))
        continue
    old = OLD / f"rec{r['rec']}_seq{r['seq']:03d}.json"
    new = png.with_suffix(".json")
    if r["already_labelled"] and old.exists() and not new.exists():
        d = json.loads(old.read_text())
        h = cv2.imread(str(png)).shape[0]
        assert (d["imageWidth"], d["imageHeight"]) == (1080, h), (old, d["imageWidth"], d["imageHeight"], h)
        d["imagePath"] = png.name; d["imageData"] = None
        new.write_text(json.dumps(d, indent=2)); n_lab += 1
print(f"{n_img} images written" + ("" if reexport else f", {n_lab} label files carried over"))

if reexport:
    info = {"date": datetime.now().isoformat(timespec="seconds"), "script": "scripts/16_export_labelling_images.py",
            "decoder": "OpenCV VideoCapture, CAP_FFMPEG backend, seek with CAP_PROP_POS_FRAMES (checked against reading from the start)",
            "opencv": cv2.__version__, "python": platform.python_version(), "platform": platform.platform(),
            "strip_rows": {str(k): v for k, v in STRIP.items()}, "split": "split_v1", "sha256": manifest}
    (out_root / "manifest.json").write_text(json.dumps(info, indent=1))
    arr = np.array([x[3:] for x in rows]) if rows else np.zeros((0, 5))
    R = [f"# Re-export of the labelling images – {out_root.relative_to(ROOT)} vs. data/labelling", "",
         f"Written by `scripts/16_export_labelling_images.py --out {out_root.relative_to(ROOT)}` on {datetime.now():%d.%m.%Y} "
         f"(OpenCV {cv2.__version__}, FFmpeg backend). Numbers only. Decision 53.", "",
         f"- Images written: {n_img}; each decoded twice (seek / from the start) with identical result; PNG read back identically.",
         f"- Compared with the first export next to the labels: {len(rows)} images.",
         f"- Mean absolute difference per image: median {np.median(arr[:, 0]):.2f}, max {arr[:, 0].max():.2f} grey levels; "
         f"largest single-pixel difference {int(arr[:, 1].max())}; identical images: {int((arr[:, 1] == 0).sum())}.",
         f"- Mean signed shift new − old over all images: blue {arr[:, 2].mean():+.2f}, green {arr[:, 3].mean():+.2f}, red {arr[:, 4].mean():+.2f}.", "",
         "| split | recording | images | mean abs. difference, median (max) | max pixel difference |", "|---|---|---|---|---|"]
    for s in ("train", "val", "test"):
        for rec in (2123, 2125):
            v = np.array([x[3:5] for x in rows if x[0] == s and x[1] == rec])
            if len(v):
                R.append(f"| {s} | {rec} | {len(v)} | {np.median(v[:, 0]):.2f} ({v[:, 0].max():.2f}) | {int(v[:, 1].max())} |")
    rep = ROOT / "reports/dataset/labels/reexport_check.md"
    rep.write_text("\n".join(R) + "\n")
    print("\n".join(R))
