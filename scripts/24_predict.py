"""Phase 3: run a trained YOLO-seg model on frames: prediction file for the scorer, or pre-labels for X-AnyLabeling.

Run:  python scripts/24_predict.py --run data/archive/models/tuersteher_runs/y26s_grey_n10_s0               val frames (default)
      python scripts/24_predict.py --run data/archive/models/tuersteher_runs/y26s_grey_n10_s0 --split train
      then:  python scripts/22_eval_masks.py --pred data/predictions/y26s_grey_n10_s0_val.json --compare data/predictions/baseline_val.json --log
Box models (decision 71): python scripts/24_predict.py --run data/archive/models/session4/y26s_box_l12_n40_s0   (detect model -> box rectangles)
      fair reference:     python scripts/24_predict.py --run data/models/session2/y26s_l12_n40_s0 --as-boxes   (v1's own boxes)
      both scored with:   python scripts/22_eval_masks.py --pred ... --gt v1.2_round12_img2_boxes
Pre-labels (decision 56), train frames of one labelling round only:
      python scripts/24_predict.py --run data/archive/models/tuersteher_runs/y26s_grey_n10_s0 --prelabel 2
      python scripts/24_predict.py --run ... --prelabel 2 --labels-out <scratch folder>      dry run elsewhere
Input:  <run>/weights/best.pt and <run>/run_info.json (as downloaded from the Kaggle notebook, unzipped into data/models/)
        images: data/images_v2/round<N>/<file>.png (the re-export, decision 53: same decoder as the videos later)
        scoring mode: data/converted/<gt>/coco/<split>.json, only the list of frames is read, no labels
        pre-label mode: splits/split_v1.json, the frames of round <N> (all must be train frames)
Output: scoring mode: data/predictions/<run name>_<split>.json   masks + scores in the scorer's format (src/tuersteher/scoring.py);
        derived from dataset frames, so it stays in data/ (git-ignored). Existing files are never overwritten.
        pre-label mode: one X-AnyLabeling 4.3.1 JSON per frame in data/labelling/round<N>/ (next to the labelling PNG; stopped if
        any of these JSONs exists already), report reports/dataset/labels/prelabel_round<N>.md.

Why this way:
- Runs locally on CPU (decision 34): the same pinned Ultralytics version as on Kaggle, and the final test scoring at the
  end of Phase 4 must run here anyway. CPU avoids known MPS bugs with wide images (docs/research/research_training.md).
- Original, not greyed images: the greyed crowd regions in the YOLO copies are a training device only (decision 41);
  the scorer handles crowds as ignore regions.
- retina_masks=True gives one mask per bee at the full 1080 x 400 image resolution, as the labels are.
- Every setting that changed between Ultralytics versions is passed explicitly (conf, iou, max_det, nms).
  conf 0.001 keeps nearly everything, so the scorer sees the whole precision-recall curve.
- Pre-labels (decision 56, lecture S.46: model labels only in train, always corrected by hand): confidence >= 0.80 -> `bee`
  (99 % right on val), 0.50-0.80 -> working label `bee_check` (David confirms or deletes; the converter rejects the label,
  so a forgotten one cannot slip into training), below 0.50 dropped. Lineage: every shape keeps the model confidence in
  `score`, the file `description` names the model and its weights hash. Polygons are the mask outline simplified by
  0.7 px; the round trip polygon -> mask is checked against the model mask and reported.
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
ap.add_argument("--gt", default="v1.2_round12_img2", help="folder under data/converted/ that lists the frames")
ap.add_argument("--imgsz", type=int, help="inference size (default: the training imgsz from run_info.json)")
ap.add_argument("--conf", type=float, default=0.001, help="lowest confidence kept (default 0.001)")
ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold (default 0.7; Ultralytics' predict default is 0.5)")
ap.add_argument("--max-det", type=int, default=300, help="detections per frame (default 300)")
ap.add_argument("--device", default="cpu", help="cpu (default), mps or a GPU index")
ap.add_argument("--name", help="output name (default: name of the run folder)")
ap.add_argument("--final-test", action="store_true", help="confirm the one-time test run at the end of Phase 4")
ap.add_argument("--prelabel", type=int, metavar="N", help="write X-AnyLabeling pre-labels for the train frames of labelling round N")
ap.add_argument("--sure", type=float, default=0.80, help="pre-labels: confidence for `bee` (default 0.80, decision 56)")
ap.add_argument("--check", type=float, default=0.50, help="pre-labels: confidence for `bee_check`, lower is dropped (default 0.50)")
ap.add_argument("--labels-out", type=Path, help="pre-labels: output folder (default data/labelling/round<N>)")
ap.add_argument("--text", help="YOLOE zero-shot: set the model's only class by this text prompt (e.g. bee); --run then holds "
                               "weights/best.pt = the downloaded yoloe weights")
ap.add_argument("--as-boxes", action="store_true", help="seg model scored as a box model: each detection becomes the filled "
                "rectangle of the model's own box (output name gets _asbox); score with --gt v1.2_round12_img2_boxes")
a = ap.parse_args()

if a.split == "test" and not a.final_test:
    sys.exit("Stopped: test frames are predicted once, at the end of Phase 4 (decisions 27, 34). That run needs --final-test.")
if a.split == "test":                                     # the freeze must exist; the access is logged (testgate)
    from tuersteher import testgate
    testgate.require("24_predict.py", f"run {a.run}")
run = a.run if a.run.is_absolute() else ROOT / a.run
weights, info_file = run / "weights/best.pt", run / "run_info.json"
if not weights.exists():
    sys.exit(f"Stopped: {weights} not found")
run_info = json.loads(info_file.read_text()) if info_file.exists() else {}
name = a.name or (run.name + ("_asbox" if a.as_boxes else ""))
rel = lambda p: str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)

if a.prelabel is None:
    OUT = ROOT / "data/predictions" / f"{name}_{a.split}.json"
    if OUT.exists():
        sys.exit(f"Stopped: {rel(OUT)} exists and is never overwritten. Use --name for a new file.")
    images = json.loads((ROOT / "data/converted" / a.gt / "coco" / f"{a.split}.json").read_text())["images"]
else:
    if not 0 < a.check < a.sure <= 1:
        sys.exit("Stopped: need 0 < --check < --sure <= 1")
    split = json.loads((ROOT / "splits/split_v1.json").read_text())
    frames = [f for f in split["frames"] if f["round"] == a.prelabel]
    if not frames:
        sys.exit(f"Stopped: split_v1 has no frames in round {a.prelabel}")
    if any(f["split"] != "train" for f in frames):
        sys.exit("Stopped: pre-labels only for train frames (lecture S.46: no model labels in val/test)")
    LBL = a.labels_out or ROOT / f"data/labelling/round{a.prelabel}"
    LBL = LBL if LBL.is_absolute() else ROOT / LBL
    existing = [f["file"] for f in frames if (LBL / Path(f["file"]).with_suffix(".json").name).exists()]
    if existing:
        sys.exit(f"Stopped: {len(existing)} label files exist already in {rel(LBL)} (e.g. {existing[0]}); never overwritten")
    images = [{"file_name": f["file"], "round": f["round"], "height": None, "width": None, "phase": f["phase"]} for f in frames]

import cv2  # noqa: E402
import ultralytics  # noqa: E402  (imported late so --help stays fast)
from ultralytics import YOLO, settings  # noqa: E402

if ultralytics.__version__ != ULTRALYTICS:
    sys.exit(f"Stopped: Ultralytics {ultralytics.__version__} installed, {ULTRALYTICS} expected (pinned in requirements.txt)")
settings.update({"sync": False})          # no usage analytics
imgsz = a.imgsz or run_info.get("train_args", {}).get("imgsz", 1088)
if a.text:                                # open-vocabulary YOLOE: one class from a text prompt, no training
    from ultralytics import YOLOE  # noqa: E402
    model = YOLOE(str(weights))
    model.set_classes([a.text], model.get_text_pe([a.text]))
else:
    model = YOLO(str(weights))
w_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
args = dict(imgsz=imgsz, conf=a.conf, iou=a.iou, max_det=a.max_det, nms=None, retina_masks=True, agnostic_nms=False,
            device=a.device, batch=1, verbose=False, save=False)


def predict(im):
    """Masks (N x H x W bool), confidences, classes of one frame, at full labelling resolution."""
    png = a.images / f"round{im['round']}" / im["file_name"]
    img = cv2.imread(str(png))
    if img is None:
        sys.exit(f"Stopped: {png} not found")
    h, w = img.shape[:2]
    if im["height"] is not None and (h, w) != (im["height"], im["width"]):
        sys.exit(f"Stopped: {png.name} is {(h, w)}, the split lists {(im['height'], im['width'])}")
    r = model.predict(str(png), **args)[0]
    if r.boxes is not None and len(r.boxes) and (a.as_boxes or (r.masks is None and getattr(model, "task", "") == "detect")):
        # box-only model (box variant), or a seg model with --as-boxes (the fair reference for box models): each box
        # becomes a filled rectangle, so mask IoU = box IoU; score it against the labels as boxes
        # (scripts/22_eval_masks.py --gt v1.2_round12_img2_boxes)
        masks = np.zeros((len(r.boxes), h, w), bool)
        for k, (x0, y0, x1, y1) in enumerate(r.boxes.xyxy.cpu().numpy().round().astype(int)):
            masks[k, max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)] = True
        return masks, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), (h, w)
    if r.masks is None:
        return np.zeros((0, h, w), bool), np.zeros(0), np.zeros(0, int), (h, w)
    masks = r.masks.data.cpu().numpy().astype(bool)
    if masks.shape[1:] != (h, w):
        sys.exit(f"Stopped: mask size {masks.shape[1:]} != image {(h, w)} for {png.name}")
    return masks, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), (h, w)


if a.prelabel is None:
    preds = []
    for im in images:
        masks, confs, classes, _ = predict(im)
        n = 0
        for m, s, c in zip(masks, confs, classes):
            if m.any():
                preds.append(pred_record(im["file_name"], m, float(s), category_id=c + 1)); n += 1
        print(f"{im['file_name']}: {n} detections")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"info": {"model": name, "script": "scripts/24_predict.py", "ultralytics": ultralytics.__version__,
                                        "weights_sha256": w_sha, "images": rel(a.images),
                                        "predict_args": args, "run_info": run_info}, "predictions": preds}))
    print(f"\nWrote {rel(OUT)} ({len(preds)} detections on {len(images)} frames)")
    sys.exit()

# ---- pre-label mode ----
from tuersteher.labels import polygon_mask  # noqa: E402


def outline(mask):
    """Mask -> polygon(s): outer contours, simplified by 0.7 px. Parts >= 20 % of the largest part are kept (policy rule 5:
    one bee in several parts shares a group_id); smaller specks are dropped."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = sorted(cs, key=cv2.contourArea, reverse=True)
    if not cs or cv2.contourArea(cs[0]) < 1:
        return []
    big = cv2.contourArea(cs[0])
    polys = [cv2.approxPolyDP(c, 0.7, True).reshape(-1, 2) for c in cs if cv2.contourArea(c) >= 0.2 * big]
    return [p for p in polys if len(p) >= 3]


def shape(label, points, conf, group_id):
    return {"review_status": "pending", "label": label, "score": round(float(conf), 4),
            "points": [[float(x), float(y)] for x, y in points], "group_id": group_id, "description": "", "difficult": False,
            "shape_type": "polygon", "flags": {}, "attributes": {}, "kie_linking": []}


files, rows = {}, []
for im in images:
    masks, confs, classes, (h, w) = predict(im)
    keep = (confs >= a.check) & (classes == 0)                # class 0 = bee (grey model has only this class)
    shapes, ious, n_bee, n_check, group = [], [], 0, 0, 0
    order = sorted(np.nonzero(keep)[0], key=lambda k: (confs[k] >= a.sure, -confs[k]))   # bee_check first in the list
    for k in order:
        polys = outline(masks[k])
        if not polys:
            continue
        label = "bee" if confs[k] >= a.sure else "bee_check"
        gid = None
        if len(polys) > 1:
            group += 1; gid = group
        back = np.zeros((h, w), bool)
        for p in polys:
            shapes.append(shape(label, p, confs[k], gid)); back |= polygon_mask(p, h, w)
        ious.append((back & masks[k]).sum() / max((back | masks[k]).sum(), 1))
        n_bee += label == "bee"; n_check += label == "bee_check"
    files[im["file_name"]] = {
        "version": "4.3.1", "flags": {}, "checked": False, "shapes": shapes, "imagePath": im["file_name"], "imageData": None,
        "imageHeight": h, "imageWidth": w,
        "description": f"pre-labelled by {name} (best.pt sha256 {w_sha[:12]}), decision 56: conf >= {a.sure} bee, "
                       f"{a.check}-{a.sure} bee_check, below dropped; to be corrected by hand"}
    ious = np.array(ious)
    rows.append(dict(file=im["file_name"], phase=im["phase"], bee=n_bee, bee_check=n_check,
                     dropped=int(((confs < a.check) & (confs >= 0.25)).sum()), split_bees=group,
                     iou_median=float(np.median(ious)) if len(ious) else float("nan"),
                     iou_min=float(ious.min()) if len(ious) else float("nan")))
    print(f"{im['file_name']}: {n_bee} bee, {n_check} bee_check, round trip IoU median {rows[-1]['iou_median']:.3f} min {rows[-1]['iou_min']:.3f}")

bad = [r for r in rows if r["iou_min"] < 0.6]
LBL.mkdir(parents=True, exist_ok=True)
for fn, d in files.items():                                    # written only after every frame went through
    (LBL / Path(fn).with_suffix(".json").name).write_text(json.dumps(d, indent=2))
if LBL.is_relative_to(ROOT / "data/labelling"):               # the real run: report in reports/
    rep = ROOT / f"reports/dataset/labels/prelabel_round{a.prelabel}.md"
    tot = lambda k: sum(r[k] for r in rows)
    lines = [f"# Pre-labels round {a.prelabel}", "",
             f"Written by `scripts/24_predict.py --prelabel {a.prelabel}`. Model `{name}` (best.pt sha256 `{w_sha[:12]}`), "
             f"images `{rel(a.images)}`, labels into `{rel(LBL)}`. Decision 56: conf >= {a.sure} -> `bee`, {a.check}-{a.sure} -> `bee_check`, below dropped.",
             f"Totals: {len(rows)} frames, {tot('bee')} `bee`, {tot('bee_check')} `bee_check` "
             f"({tot('bee_check') / len(rows):.1f} per frame to confirm or delete), {tot('dropped')} dropped between 0.25 and {a.check}.",
             "Round trip = IoU between the written polygon (filled) and the model mask; checks that the JSON says what the model said.", "",
             "| frame | light | bee | bee_check | dropped (0.25-0.5) | bees in several parts | round trip IoU median | min |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['file']} | {r['phase']} | {r['bee']} | {r['bee_check']} | {r['dropped']} | {r['split_bees']} | {r['iou_median']:.3f} | {r['iou_min']:.3f} |" for r in rows]
    rep.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {len(files)} label files to {rel(LBL)}, report {rel(rep)}")
else:
    print(f"\nWrote {len(files)} label files to {rel(LBL)} (dry run: no report)")
if bad:
    print(f"WARNING: round trip IoU < 0.6 in {len(bad)} frames: {[r['file'] for r in bad]}")
