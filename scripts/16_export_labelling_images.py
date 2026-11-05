"""Phase 2 step 5: export the labelling images of split v1 and carry over existing labels.

Run:  python scripts/16_export_labelling_images.py
Output: data/labelling/round1/<file>.png, data/labelling/round2/<file>.png (git-ignored, dataset excerpts)
PNG (lossless) instead of JPEG, so the model trains on the same pixels it later sees in the decoded video.
Labels from the tool test (reports/phase2/tooltest/images/*.json, same strip, same frame 900) are copied
next to their new image, with imagePath updated. Existing files are never overwritten.
"""
import json, shutil
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
split = json.loads((ROOT / "splits/split_v1.json").read_text())
STRIP = {2123: (700, 1100), 2125: (680, 1120)}
OLD = ROOT / "reports/phase2/tooltest/images"
n_img = n_lab = 0
for r in split["frames"]:
    out = ROOT / "data/labelling" / f"round{r['round']}"; out.mkdir(parents=True, exist_ok=True)
    png = out / r["file"]
    if not png.exists():
        cap = cv2.VideoCapture(str(ROOT / f"data/raw/videos/rec{r['rec']}_seq{r['seq']:03d}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"]); ok, f = cap.read(); cap.release()
        assert ok, r
        y0, y1 = STRIP[r["rec"]]; cv2.imwrite(str(png), f[y0:y1]); n_img += 1
    old = OLD / f"rec{r['rec']}_seq{r['seq']:03d}.json"
    new = png.with_suffix(".json")
    if r["already_labelled"] and old.exists() and not new.exists():
        d = json.loads(old.read_text())
        h = cv2.imread(str(png)).shape[0]
        assert (d["imageWidth"], d["imageHeight"]) == (1080, h), (old, d["imageWidth"], d["imageHeight"], h)
        d["imagePath"] = png.name; d["imageData"] = None
        new.write_text(json.dumps(d, indent=2)); n_lab += 1
print(f"{n_img} images written, {n_lab} label files carried over")
