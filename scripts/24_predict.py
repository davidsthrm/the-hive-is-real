"""Phase 3 step 5: run a trained YOLO-seg model on the labelled frames and write a prediction file for the scorer.

Run:  python scripts/24_predict.py --run data/models/tuersteher_runs/y26s_grey_n10_s0               val frames (default)
      python scripts/24_predict.py --run data/models/tuersteher_runs/y26s_grey_n10_s0 --split train
      then:  python scripts/22_eval_masks.py --pred data/predictions/y26s_grey_n10_s0_val.json --compare data/predictions/baseline_val.json --log
Input:  <run>/weights/best.pt and <run>/run_info.json (as downloaded from the Kaggle notebook, unzipped into data/models/)
        images: data/images_v2/round<N>/<file>.png (the re-export, decision 53: same decoder as the videos later)
        data/converted/<gt>/coco/<split>.json  only the list of frames is read, no labels
Output: data/predictions/<run name>_<split>.json   masks + scores in the scorer's format (src/tuersteher/scoring.py);
        derived from dataset frames, so it stays in data/ (git-ignored). Existing files are never overwritten.

Why this way:
- Runs locally on CPU (decision 34): the same pinned Ultralytics version as on Kaggle, and the final test scoring at the
  end of Phase 4 must run here anyway. CPU avoids known MPS bugs with wide images (docs/research_training.md).
- Original, not greyed images: the greyed crowd regions in the YOLO copies are a training device only (decision 41);
  the scorer handles crowds as ignore regions.
- retina_masks=True gives one mask per bee at the full 1080 x 400 image resolution, as the labels are.
- Every setting that changed between Ultralytics versions is passed explicitly (conf, iou, max_det, nms).
  conf 0.001 keeps nearly everything, so the scorer sees the whole precision-recall curve.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from tuersteher.scoring import pred_record

ROOT = Path(__file__).resolve().parents[1]
ULTRALYTICS = "8.4.208"

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run", type=Path, required=True, help="run folder with weights/best.pt and run_info.json")
ap.add_argument("--split", choices=["train", "val", "test"], default="val", help="labelled frames to predict (default val)")
ap.add_argument("--images", type=Path, default=ROOT / "data/images_v2", help="root of round<N>/ images (default data/images_v2)")
ap.add_argument("--gt", default="v1.1_round1_reviewed_img2", help="folder under data/converted/ that lists the frames")
ap.add_argument("--imgsz", type=int, help="inference size (default: the training imgsz from run_info.json)")
ap.add_argument("--conf", type=float, default=0.001, help="lowest confidence kept (default 0.001)")
ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold (default 0.7; Ultralytics' predict default is 0.5)")
ap.add_argument("--max-det", type=int, default=300, help="detections per frame (default 300)")
ap.add_argument("--device", default="cpu", help="cpu (default), mps or a GPU index")
ap.add_argument("--name", help="output name (default: name of the run folder)")
ap.add_argument("--final-test", action="store_true", help="confirm the one-time test run at the end of Phase 4")
a = ap.parse_args()

if a.split == "test" and not a.final_test:
    sys.exit("Stopped: test frames are predicted once, at the end of Phase 4 (decisions 27, 34). That run needs --final-test.")
run = a.run if a.run.is_absolute() else ROOT / a.run
weights, info_file = run / "weights/best.pt", run / "run_info.json"
if not weights.exists():
    sys.exit(f"Stopped: {weights} not found")
run_info = json.loads(info_file.read_text()) if info_file.exists() else {}
name = a.name or run.name
OUT = ROOT / "data/predictions" / f"{name}_{a.split}.json"
if OUT.exists():
    sys.exit(f"Stopped: {OUT.relative_to(ROOT)} exists and is never overwritten. Use --name for a new file.")

import ultralytics  # noqa: E402  (imported late so --help stays fast)
from ultralytics import YOLO, settings  # noqa: E402

if ultralytics.__version__ != ULTRALYTICS:
    sys.exit(f"Stopped: Ultralytics {ultralytics.__version__} installed, {ULTRALYTICS} expected (pinned in requirements.txt)")
settings.update({"sync": False})          # no usage analytics
imgsz = a.imgsz or run_info.get("train_args", {}).get("imgsz", 1088)
images = json.loads((ROOT / "data/converted" / a.gt / "coco" / f"{a.split}.json").read_text())["images"]
model = YOLO(str(weights))
args = dict(imgsz=imgsz, conf=a.conf, iou=a.iou, max_det=a.max_det, nms=None, retina_masks=True, agnostic_nms=False,
            device=a.device, batch=1, verbose=False, save=False)
preds = []
for im in images:
    png = a.images / f"round{im['round']}" / im["file_name"]
    r = model.predict(str(png), **args)[0]
    n = 0
    if r.masks is not None:
        masks = r.masks.data.cpu().numpy().astype(bool)
        if masks.shape[1:] != (im["height"], im["width"]):
            sys.exit(f"Stopped: mask size {masks.shape[1:]} != image {(im['height'], im['width'])} for {png.name}")
        for m, s, c in zip(masks, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            if m.any():
                preds.append(pred_record(im["file_name"], m, float(s), category_id=c + 1)); n += 1
    print(f"{im['file_name']}: {n} detections")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({"info": {"model": name, "script": "scripts/24_predict.py", "ultralytics": ultralytics.__version__,
                                    "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                                    "images": str(a.images.relative_to(ROOT)) if a.images.is_relative_to(ROOT) else str(a.images),
                                    "predict_args": args, "run_info": run_info}, "predictions": preds}))
print(f"\nWrote {OUT.relative_to(ROOT)} ({len(preds)} detections on {len(images)} frames)")
