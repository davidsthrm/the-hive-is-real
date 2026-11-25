"""Phase 4 side track (decisions 64, 70): build the external pretraining data from Sledevic v6, and our n40 as boxes.

Run:  .venv/bin/python scripts/38_external_data.py --limit 20 --out-name external_v6_debug      quick check
      .venv/bin/python scripts/38_external_data.py                                              all labelled v6 frames
      .venv/bin/python scripts/38_external_data.py --ours-boxes                                 our n40 + val as boxes
      .venv/bin/python scripts/38_external_data.py --pack                                       Kaggle upload zips
Input:  data/archive/external/Labeled dataset for bee detection and direction estimation on beehive landing boards/detection/
          _bee_<session>/images/*.jpg + labels/*.txt (YOLO boxes, class 0 = bee; Sledevic & Matuzevicius 2024, CC BY 4.0, v6)
        data/archive/models/sam2/sam2.1_b.pt (box -> mask tool, chosen by the val box test: median IoU 0.879 with our hand masks)
        --ours-boxes: data/converted/v1.2_round12_img2/yolo/ (greyed train images, seg labels, train_n40.txt, val)
Output: data/converted/<out-name>/  (default external_v6)
          images/<session>_<file>.jpg     the v6 frames (unchanged, full 1920 x 1080)
          labels_det/<same>.txt           the original v6 boxes (box variant: no model-made labels at all)
          labels_seg/<same>.txt           one polygon per box from SAM 2.1-b (seg variant: model labels, train only, S.46)
          manifest.json                   source, licence, sessions, counts, SAM settings, mask checks
        The notebook copies images/ plus labels_det/ or labels_seg/ (as labels/) into Ultralytics' layout, so the
        frames are uploaded once.
        --pack: data/archive/kaggle_upload/<out-name>.zip (frames resized to 1088 px wide = the training size) and
          v1.2_round12_img2_boxes.zip, both entered in data/archive/kaggle_upload/MANIFEST.json
        --ours-boxes: data/archive/converted/v1.2_round12_img2_boxes/yolo/  same images as v1, each bee polygon -> its box
          (data.yaml, data_n40.yaml, train_n40.txt), for the box-variant fine-tune and its val score.

Why this way:
- All labelled v6 frames, not a sample: pretraining cost is set by epochs x frames in the notebook, so more distinct
  frames give more variety for the same GPU time.
- Box -> mask with SAM 2.1-b, box prompts, the same way it was measured on our val bees. Checks per mask: empty masks
  and masks covering < 20 % of their box are dropped from the seg labels (counted); the box labels keep every bee.
- The box variant exists because the pipeline only needs the bee's centre: on all 3,877 hand-labelled bees the box
  centre is at most 5.6 px from the mask centroid and the on-board decision never differs (17.11.).
- External data never enters val or test (decision 64); everything here is train data for stage 1 only.
"""
import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/archive/external/Labeled dataset for bee detection and direction estimation on beehive landing boards/detection"
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out-name", default="external_v6", help="folder under data/converted/ (default external_v6)")
ap.add_argument("--limit", type=int, help="only N frames (random, seed 20261117), for a quick check")
ap.add_argument("--sam", default="data/archive/models/sam2/sam2.1_b.pt", help="SAM weights (default SAM 2.1-b)")
ap.add_argument("--device", default="mps", help="mps (default; same masks as cpu on the val test) or cpu")
ap.add_argument("--min-fill", type=float, default=0.2, help="drop masks covering less than this share of their box (default 0.2)")
ap.add_argument("--ours-boxes", action="store_true", help="only write v1.2_round12_img2_boxes (our labels as boxes)")
ap.add_argument("--pack", action="store_true", help="write the Kaggle upload zips (external frames resized to --pack-width)")
ap.add_argument("--pack-width", type=int, default=1088, help="--pack: frame width in the zip (default 1088 = training imgsz)")
a = ap.parse_args()
rel = lambda p: str(p.relative_to(ROOT))

if a.pack:
    # Upload size: 6,644 originals are ~6 GB. Training letterboxes every frame to imgsz 1088 anyway, so frames resized to
    # 1088 px wide (INTER_AREA, JPEG q95) give the trainer the same pixels; YOLO labels are relative and stay valid.
    import hashlib
    import zipfile
    import cv2
    UP = ROOT / "data/archive/kaggle_upload"
    ext, ours = ROOT / "data/archive/converted" / a.out_name, ROOT / "data/archive/converted/v1.2_round12_img2_boxes"
    zips = {UP / f"{a.out_name}.zip": ext, UP / "v1.2_round12_img2_boxes.zip": ours}
    for z in zips:
        if z.exists():
            sys.exit(f"Stopped: {rel(z)} exists and is never overwritten")
    content = {}
    with zipfile.ZipFile(UP / f"{a.out_name}.zip", "w", zipfile.ZIP_STORED) as zf:
        man = json.loads((ext / "manifest.json").read_text())
        man["packed"] = {"width": a.pack_width, "interpolation": "INTER_AREA", "jpeg_quality": 95,
                         "why": "training resizes to imgsz 1088 anyway; ~6x smaller upload"}
        for f in sorted((ext / "images").glob("*.jpg")):
            im = cv2.imread(str(f))
            h, w = im.shape[:2]
            im = cv2.resize(im, (a.pack_width, round(h * a.pack_width / w)), interpolation=cv2.INTER_AREA)
            data = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
            arc = f"{a.out_name}/images/{f.name}"
            zf.writestr(arc, data); content[arc] = hashlib.sha256(data).hexdigest()
        for sub in ("labels_det", "labels_seg"):
            for f in sorted((ext / sub).glob("*.txt")):
                arc = f"{a.out_name}/{sub}/{f.name}"
                zf.write(f, arc); content[arc] = hashlib.sha256(f.read_bytes()).hexdigest()
        zf.writestr(f"{a.out_name}/manifest.json", json.dumps(man, indent=1))
    with zipfile.ZipFile(UP / "v1.2_round12_img2_boxes.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted((ours / "yolo").rglob("*")):
            if f.is_file() and f.suffix != ".cache" and f.name != ".DS_Store":
                arc = f"v1.2_round12_img2_boxes/{f.relative_to(ours)}"
                zf.write(f, arc); content[arc] = hashlib.sha256(f.read_bytes()).hexdigest()
    assert not any("/test/" in k for k in content), "test data must never go to Kaggle (decision 34)"
    mf = UP / "MANIFEST.json"
    M_ = json.loads(mf.read_text())
    for z, src in zips.items():
        pre = z.stem + "/"
        M_["zips"][z.name] = {"kaggle_dataset": "tuersteher-trainval-v12 (new version, keep the existing files)", "session": 4,
                              "notebook": "external_pretrain.ipynb", "uploaded": None,
                              "sha256": hashlib.sha256(z.read_bytes()).hexdigest(), "folders": [z.stem],
                              "n_files": sum(k.startswith(pre) for k in content),
                              "content_sha256": {k: v for k, v in content.items() if k.startswith(pre)}}
    mf.write_text(json.dumps(M_, indent=1))
    for z in zips:
        print(f"Wrote {rel(z)} ({z.stat().st_size / 1e6:.0f} MB)")
    print(f"Updated {rel(mf)} (set 'uploaded' after the upload)")
    sys.exit()

if a.ours_boxes:
    src, dst = ROOT / "data/converted/v1.2_round12_img2/yolo", ROOT / "data/archive/converted/v1.2_round12_img2_boxes/yolo"
    cdst = dst.parent / "coco"
    if not cdst.exists():          # val labels as boxes for the scorer: every bee mask -> its filled box; crowd regions unchanged
        from pycocotools import mask as M
        from tuersteher.labels import rle
        cdst.mkdir(parents=True)
        for split in ("train", "val"):
            c = json.loads((ROOT / "data/converted/v1.2_round12_img2/coco" / f"{split}.json").read_text())
            ims = {i["id"]: i for i in c["images"]}
            for an in c["annotations"]:
                if an["iscrowd"]:
                    continue
                im = ims[an["image_id"]]
                x, y, w, h = an["bbox"]
                m = np.zeros((im["height"], im["width"]), bool)
                m[int(round(y)):int(round(y + h)), int(round(x)):int(round(x + w))] = True
                an["segmentation"] = rle(m); an["area"] = int(m.sum())
            c.setdefault("info", {})["note"] = "bee masks replaced by their filled boxes (scripts/38_external_data.py --ours-boxes)"
            (cdst / f"{split}.json").write_text(json.dumps(c))
        print(f"Wrote {rel(cdst)} (labels as boxes for scoring)")
    if dst.exists():
        sys.exit(f"{rel(dst)} exists and is never overwritten")
    n = 0
    for split in ("train", "val"):
        (dst / "labels" / split).mkdir(parents=True)
        shutil.copytree(src / "images" / split, dst / "images" / split)
        for f in sorted((src / "labels" / split).glob("*.txt")):
            out = []
            for line in f.read_text().splitlines():
                v = [float(x) for x in line.split()]
                xs, ys = v[1::2], v[2::2]
                x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                out.append(f"{int(v[0])} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}")
                n += 1
            (dst / "labels" / split / f.name).write_text("\n".join(out) + ("\n" if out else ""))
    shutil.copy(src / "train_n40.txt", dst / "train_n40.txt")
    (dst / "data.yaml").write_text("# v1.2_round12_img2 as boxes (scripts/38_external_data.py --ours-boxes): train + val only\n"
                                   "train: images/train\nval: images/val\nnames:\n  0: bee\n")
    (dst / "data_n40.yaml").write_text("# v1.2_round12_img2 as boxes, subset n40 (same frames as detector v1)\n"
                                       "train: train_n40.txt\nval: images/val\nnames:\n  0: bee\n")
    print(f"Wrote {rel(dst)}: {n} boxes from the polygons of v1.2_round12_img2")
    sys.exit()

OUT = ROOT / "data/archive/converted" / a.out_name
if OUT.exists():
    sys.exit(f"Stopped: {rel(OUT)} exists and is never overwritten")
frames = []
for sess in sorted(SRC.glob("_bee_*")):
    for lab in sorted((sess / "labels").glob("*.txt")):
        img = sess / "images" / (lab.stem + ".jpg")
        boxes = [l.split() for l in lab.read_text().splitlines() if l.strip()]
        if img.exists() and boxes:
            frames.append((sess.name.lstrip("_"), img, boxes))
if a.limit:
    frames = random.Random(20261117).sample(frames, a.limit)
print(f"{len(frames)} labelled frames with >= 1 box")

import cv2  # noqa: E402
from ultralytics import SAM  # noqa: E402

sam = SAM(str(ROOT / a.sam))
for d in ("images", "labels_det", "labels_seg"):
    (OUT / d).mkdir(parents=True)
stats = {"boxes": 0, "masks_kept": 0, "dropped_empty": 0, "dropped_low_fill": 0, "per_session": {}}
fills, secs = [], []
for k, (sess, img_path, boxes) in enumerate(frames):
    name = f"{sess}_{img_path.stem}"
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    xyxy = []
    for b in boxes:
        _, cx, cy, bw, bh = map(float, b)
        xyxy.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    t = time.perf_counter()
    r = sam(img, bboxes=xyxy, device=a.device, verbose=False)[0]
    secs.append(time.perf_counter() - t)
    masks = r.masks.data.cpu().numpy().astype(np.uint8)
    seg = []
    for (x0, y0, x1, y1), m in zip(xyxy, masks):
        stats["boxes"] += 1
        area_box = max((x1 - x0) * (y1 - y0), 1.0)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            stats["dropped_empty"] += 1
            continue
        c = max(cs, key=cv2.contourArea)
        fill = cv2.contourArea(c) / area_box
        fills.append(fill)
        if fill < a.min_fill or len(c) < 3:
            stats["dropped_low_fill"] += 1
            continue
        c = cv2.approxPolyDP(c, 0.7, True).reshape(-1, 2)
        if len(c) < 3:
            stats["dropped_low_fill"] += 1
            continue
        seg.append("0 " + " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in c))
        stats["masks_kept"] += 1
    shutil.copy(img_path, OUT / "images" / f"{name}.jpg")
    (OUT / "labels_det" / f"{name}.txt").write_text("\n".join(" ".join(b) for b in boxes) + "\n")
    (OUT / "labels_seg" / f"{name}.txt").write_text("\n".join(seg) + ("\n" if seg else ""))
    ps = stats["per_session"].setdefault(sess, {"frames": 0, "boxes": 0})
    ps["frames"] += 1; ps["boxes"] += len(boxes)
    if k % 200 == 0:
        print(f"  {k}/{len(frames)} {name}: {len(boxes)} boxes, {len(seg)} masks, {secs[-1]:.2f} s")
fills = np.array(fills)
manifest = {"source": "Sledevic & Matuzevicius (2024) Data in Brief 52, 110060; Mendeley Data 8gb9r2yhfc v6 (27.08.2024), detection/",
            "licence": "CC BY 4.0", "script": "scripts/38_external_data.py", "frames": len(frames), **stats,
            "sam": a.sam, "device": a.device, "min_fill": a.min_fill, "polygon_simplify_px": 0.7,
            "mask_fill_of_box": {"p10": float(np.percentile(fills, 10)), "p50": float(np.median(fills)), "p90": float(np.percentile(fills, 90))},
            "seconds_per_frame_p50": float(np.median(secs)), "use": "stage-1 pretraining only (train); never val/test (decision 64)"}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
print(json.dumps({k: manifest[k] for k in ("frames", "boxes", "masks_kept", "dropped_empty", "dropped_low_fill", "mask_fill_of_box")}, indent=1))
print(f"Wrote {rel(OUT)}")
