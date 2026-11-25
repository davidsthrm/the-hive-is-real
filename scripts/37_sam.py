"""Phase 4 side track (decision 64): SAM models on the val frames - box->mask quality, and SAM 3 zero-shot detection.

Run:  .venv/bin/python scripts/37_sam.py --mode boxes --model data/archive/models/sam2/sam2.1_b.pt   box prompts from the hand labels
      .venv/bin/python scripts/37_sam.py --mode boxes --model data/archive/models/sam3/sam3.pt
      .venv/bin/python scripts/37_sam.py --mode text --model data/archive/models/sam3/sam3.pt   SAM 3 zero-shot, prompt "bee"
      then:  .venv/bin/python scripts/22_eval_masks.py --pred data/archive/predictions/sam3_text_bee_val.json \
                 --compare data/predictions/y26s_l12_n40_s0_val.json --out reports/detector/sam3/eval/comparison --log
Input:  data/converted/v1.2_round12_img2/coco/val.json (hand labels; boxes and masks), data/images_v2/round<N>/<file>.png
        SAM weights: data/archive/models/sam2/sam2.1_b.pt (Ultralytics release asset, downloaded 17.11.), data/archive/models/sam3/sam3.pt (gated facebook/sam3, access granted)
Output: --mode boxes: reports/detector/sam_box_to_mask/box_to_mask_<model>_val.json + .md   mask IoU of the SAM mask with the hand mask
          for every hand-labelled bee (numbers only), median / p10 / p90 and share with IoU >= 0.5 / 0.75, per light phase
        --mode text: data/archive/predictions/sam3_text_<prompt>_val.json   predictions in the scorer format (src/tuersteher/scoring.py)

Why this way:
- Box->mask (external data, decision 64): Sledevic (2023) has boxes only, so a SAM model turns each box into a mask
  for training. Which SAM is better is measured, not assumed: on our val frames each hand-labelled bee's box is the
  prompt and the hand mask is the reference (hand labels are the truth, no model judges another model, S.46). Val is
  only read here, nothing is trained or tuned on it except this choice of the mask tool for external train data.
- Zero-shot SAM 3 (text prompt "bee") is a detector without any of our labels: scored like every other detector
  with scripts/22_eval_masks.py on val, as the "no training at all" point of the comparison.
- Runs on the Mac CPU: 12 val frames only. Same strip images as every model (decision 53).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--mode", choices=["boxes", "text"], required=True)
ap.add_argument("--model", required=True, help="sam2.1_b.pt, sam2.1_l.pt, or data/archive/models/sam3/sam3.pt")
ap.add_argument("--prompt", default="bee", help="text prompt for --mode text (default bee)")
ap.add_argument("--conf", type=float, default=0.05, help="--mode text: lowest score kept (default 0.05)")
ap.add_argument("--gt", default="v1.2_round12_img2", help="folder under data/converted/")
ap.add_argument("--device", default="cpu")
ap.add_argument("--imgsz", type=int, help="--mode text: SAM 3 input size (Ultralytics default 644; SAM 3 native 1008)")
ap.add_argument("--limit", type=int, help="only the first N frames (quick check)")
a = ap.parse_args()

import cv2  # noqa: E402
from pycocotools import mask as M  # noqa: E402
from tuersteher.scoring import pred_record  # noqa: E402

coco = json.loads((ROOT / "data/converted" / a.gt / "coco/val.json").read_text())
images = coco["images"][: a.limit] if a.limit else coco["images"]
by_img = {}
for an in coco["annotations"]:
    by_img.setdefault(an["image_id"], []).append(an)
model_path = a.model if not a.model.startswith("data/") else str(ROOT / a.model)
mname = Path(a.model).stem.replace(".", "")
is_sam3 = "sam3" in mname
img_path = lambda im: ROOT / "data/images_v2" / f"round{im['round']}" / im["file_name"]


def unsure(an):
    f = an.get("attributes", {}).get("flags", {})
    return bool(f.get("unsure")) if isinstance(f, dict) else "unsure" in f


if a.mode == "boxes":
    if is_sam3:
        from ultralytics.models.sam import SAM3Predictor
        pred = SAM3Predictor(overrides=dict(model=model_path, device=a.device, verbose=False, save=False))
        run = lambda img, boxes: pred(source=img, bboxes=boxes)[0]
    else:
        from ultralytics import SAM
        sam = SAM(model_path)
        run = lambda img, boxes: sam(img, bboxes=boxes, device=a.device, verbose=False)[0]
    rows, secs = [], []
    for im in images:
        anns = [an for an in by_img.get(im["id"], []) if not an["iscrowd"] and not unsure(an)]
        if not anns:
            continue
        img = cv2.imread(str(img_path(im)))
        boxes = [[x, y, x + w, y + h] for x, y, w, h in (an["bbox"] for an in anns)]
        t = time.perf_counter()
        r = run(img, boxes)
        secs.append(time.perf_counter() - t)
        masks = r.masks.data.cpu().numpy().astype(bool)
        if masks.shape[0] != len(anns) or masks.shape[1:] != img.shape[:2]:
            sys.exit(f"Stopped: {im['file_name']}: {masks.shape} masks for {len(anns)} boxes on {img.shape[:2]}")
        for an, m in zip(anns, masks):
            seg = an["segmentation"]
            gt = M.decode(seg if isinstance(seg, dict) else M.merge(M.frPyObjects(seg, im["height"], im["width"]))).astype(bool)
            iou = (gt & m).sum() / max((gt | m).sum(), 1)
            rows.append((im["phase"], float(iou)))
        print(f"{im['file_name']}: {len(anns)} boxes, median IoU {np.median([r_[1] for r_ in rows[-len(anns):]]):.3f}, {secs[-1]:.1f} s")
    out = ROOT / "reports/detector/sam_box_to_mask"
    out.mkdir(parents=True, exist_ok=True)
    res = {"model": a.model, "gt": a.gt, "frames": len(secs), "bees": len(rows), "device": a.device,
           "seconds_per_frame": {"p50": float(np.median(secs)), "max": float(np.max(secs))}, "groups": {}}
    L = [f"# Box -> mask quality of {a.model} on val", "",
         "Written by `scripts/37_sam.py --mode boxes`. Prompt = the box of each hand-labelled bee (crowd regions and unsure bees left out); "
         "reference = its hand mask (labels v1.2). Higher IoU = the SAM mask is closer to how we label a bee.", "",
         "| subgroup | bees | IoU median | p10 | p90 | IoU >= 0.5 | IoU >= 0.75 |", "|---|---|---|---|---|---|---|"]
    for g in ["2123 all", "even", "sunny"]:
        x = np.array([i for ph, i in rows if g == "2123 all" or ph == g])
        if not len(x):
            continue
        s = {"n": int(len(x)), "median": float(np.median(x)), "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90)),
             "ge50": float((x >= 0.5).mean()), "ge75": float((x >= 0.75).mean())}
        res["groups"][g] = s
        L.append(f"| {g} | {s['n']} | {s['median']:.3f} | {s['p10']:.3f} | {s['p90']:.3f} | {s['ge50']:.1%} | {s['ge75']:.1%} |")
    L += ["", f"CPU time per frame (all boxes of a frame in one call): median {np.median(secs):.1f} s ({a.device})."]
    (out / f"box_to_mask_{mname}_val.json").write_text(json.dumps(res, indent=1))
    (out / f"box_to_mask_{mname}_val.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[-6:]))
    print("wrote", (out / f"box_to_mask_{mname}_val.md").relative_to(ROOT))
    sys.exit()

# ---- text mode: SAM 3 zero-shot detector
if not is_sam3:
    sys.exit("Stopped: --mode text needs SAM 3")
OUT = ROOT / "data/predictions" / (f"sam3_text_{a.prompt.replace(' ', '_')}" + (f"_i{a.imgsz}" if a.imgsz else "") + "_val.json")
if OUT.exists() and not a.limit:
    sys.exit(f"Stopped: {OUT.relative_to(ROOT)} exists and is never overwritten")
from ultralytics.models.sam import SAM3SemanticPredictor  # noqa: E402
pred = SAM3SemanticPredictor(overrides=dict(model=model_path, conf=a.conf, task="segment", mode="predict",
                                            device=a.device, verbose=False, save=False, **({"imgsz": a.imgsz} if a.imgsz else {})))
preds, secs = [], []
for im in images:
    img = cv2.imread(str(img_path(im)))
    t = time.perf_counter()
    pred.set_image(img)
    r = pred(text=[a.prompt])[0]
    secs.append(time.perf_counter() - t)
    n = 0
    if r.masks is not None:
        for m, s in zip(r.masks.data.cpu().numpy().astype(bool), r.boxes.conf.cpu().numpy()):
            if m.shape != img.shape[:2]:
                sys.exit(f"Stopped: mask {m.shape} vs image {img.shape[:2]}")
            if m.any():
                preds.append(pred_record(im["file_name"], m, float(s))); n += 1
    print(f"{im['file_name']}: {n} detections, {secs[-1]:.1f} s")
if a.limit:
    sys.exit(f"--limit: nothing written ({len(preds)} detections on {len(images)} frames)")
OUT.write_text(json.dumps({"info": {"model": f"sam3_text_{a.prompt}", "script": "scripts/37_sam.py", "weights": a.model,
                                    "prompt": a.prompt, "conf": a.conf, "imgsz": a.imgsz or 644, "device": a.device, "images": "data/images_v2",
                                    "seconds_per_frame_p50": float(np.median(secs)),
                                    "run_info": {"model": "sam3.pt", "variant": "sam3_zero_shot", "n_train": 0}},
                           "predictions": preds}))
print(f"Wrote {OUT.relative_to(ROOT)} ({len(preds)} detections, {np.median(secs):.1f} s/frame)")
