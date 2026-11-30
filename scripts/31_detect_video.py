"""Phase 4 step 2a: run a trained YOLO-seg detector on every frame of whole sequences and cache the detections.

Run:  .venv/bin/python scripts/31_detect_video.py --clip V1                        the sequences of a val GT clip
      .venv/bin/python scripts/31_detect_video.py --rec 2123 --seqs 26 27 28        any non-test sequences
      .venv/bin/python scripts/31_detect_video.py --clip V1 --run data/archive/models/session3/y8s_grey_l12_n40_s0   other detector
      .venv/bin/python scripts/31_detect_video.py --rec 2123 --seqs 63 --frames 120  quick check on the first 120 frames
Input:  <run>/weights/best.pt + run_info.json (default: detector v1, data/models/session2/y26s_l12_n40_s0, decision 63)
        data/raw/videos/rec<REC>_seq<IDX>.mp4 (decoded with the pinned OpenCV, decision 53)
        config/gt_clips_v1.json (--clip), splits/split_v1.json (test blocks and all of 2125 are refused before the freeze)
Output: data/detections/<run name>/rec<REC>_seq<IDX>.jsonl.gz   one line per frame:
          {"f": frame in the sequence, "dets": [[x1, y1, x2, y2, conf, cls, cx, cy, area, rle_counts], ...]}
          boxes and mask centroids in full-resolution pixels of the portrait frame (as config/roi.json);
          masks as COCO RLE of the labelling strip (rows STRIP[rec], 1080 wide), so the renderer can draw them.
        data/detections/<run name>/rec<REC>_seq<IDX>.meta.json      settings, weights hash, versions, latency p50/p90/p99
        Derived from dataset frames, so everything stays in data/ (git-ignored). Existing files are never overwritten.

Why this way:
- Detection and tracking are separate steps: the detector runs once per sequence (~0.08 s/frame on the Mac CPU,
  decision 67), the tracker grid (step 4) then replays the cached detections in seconds instead of re-running the
  model for every tracker setting. It is also what the renderer and the stay extraction read.
- Same input as training and scoring: the labelling strip (rows 700-1100 in 2123, 680-1120 in 2125) of the full
  frame, at the training imgsz, retina masks at strip resolution. On board = mask centroid inside ROI v1 (policy rule 2).
- conf floor 0.05 keeps the low-score detections the second stage of ByteTrack-style trackers uses; each tracker
  config then sets its own thresholds. NMS IoU 0.7 and max_det 300 as in scoring (scripts/24_predict.py).
- Latency per frame is logged as a distribution (p50/p90/p99, batch 1, CPU; lecture S.39-41).
- Test sequences (test blocks of split_v1 and all of 2125) need --final-test: they are run only after the freeze
  (one-time test, Phase 5 dwell times on 2125).
"""
import argparse
import gzip
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ULTRALYTICS = "8.4.208"
SEQ_FRAMES = 1800
STRIP = {2123: (700, 1100), 2125: (680, 1120)}
DEFAULT_RUN = ROOT / "data/models/session2/y26s_l12_n40_s0"

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--clip", help="clip id from config/gt_clips_v1.json (e.g. V1, V2)")
ap.add_argument("--rec", type=int, choices=[2123, 2125], help="recording (with --seqs)")
ap.add_argument("--seqs", type=int, nargs="+", help="sequence indices (with --rec)")
ap.add_argument("--run", type=Path, default=DEFAULT_RUN, help="run folder with weights/best.pt (default: detector v1)")
ap.add_argument("--conf", type=float, default=0.05, help="lowest confidence kept (default 0.05)")
ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU (default 0.7, as in scoring)")
ap.add_argument("--max-det", type=int, default=300, help="detections per frame (default 300)")
ap.add_argument("--imgsz", type=int, help="inference size (default: training imgsz from run_info.json)")
ap.add_argument("--device", default="cpu", help="cpu (default) or mps")
ap.add_argument("--nms-free", action="store_true", help="use YOLO26's NMS-free one-to-one head (nms=False) instead of the "
                "one-to-many head + box NMS at --iou (default, nms=None)")
ap.add_argument("--tag", help="extra name part of the cache folder (<detector>__<tag>) for a predict-setting variant")
ap.add_argument("--out-root", type=Path, help="write under this folder instead of data/detections (setting searches)")
ap.add_argument("--frames", type=int, help="only the first N frames of each sequence (quick check; written with a _firstN suffix)")
ap.add_argument("--final-test", action="store_true", help="allow test sequences (only after the freeze)")
a = ap.parse_args()

rel = lambda p: str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
if a.clip:
    clips = {c["id"]: c for c in json.loads((ROOT / "config/gt_clips_v1.json").read_text())["clips"]}
    if a.clip not in clips:
        sys.exit(f"Stopped: unknown clip {a.clip}; known: {sorted(clips)}")
    rec, seqs = clips[a.clip]["rec"], clips[a.clip]["seqs"]
elif a.rec and a.seqs:
    rec, seqs = a.rec, a.seqs
else:
    sys.exit("Stopped: give --clip or --rec with --seqs")

blocks = json.loads((ROOT / "splits/split_v1.json").read_text())["blocks_rec2123"]
test = [s for s in seqs if rec == 2125 or s in blocks["test"]]
if test and not a.final_test:
    sys.exit(f"Stopped: rec {rec} seq {test} are test sequences; they are run only after the freeze (needs --final-test)")
if test:                                                  # the freeze must exist; the access is logged (testgate)
    from tuersteher import testgate
    testgate.require("31_detect_video.py", f"rec {rec} seq {test}")
run = a.run if a.run.is_absolute() else ROOT / a.run
weights = run / "weights/best.pt"
if not weights.exists():
    sys.exit(f"Stopped: {rel(weights)} not found")
run_info = json.loads((run / "run_info.json").read_text()) if (run / "run_info.json").exists() else {}
OUT = (a.out_root or ROOT / "data/detections") / (run.name + (f"__{a.tag}" if a.tag else ""))
suffix = f"_first{a.frames}" if a.frames else ""
todo = []
for s in seqs:
    f = OUT / f"rec{rec}_seq{s:03d}{suffix}.jsonl.gz"
    video = ROOT / f"data/raw/videos/rec{rec}_seq{s:03d}.mp4"
    if not video.exists():
        sys.exit(f"Stopped: {rel(video)} missing (scripts/02_download_sequences.py)")
    if f.exists():
        print(f"skip {rel(f)} (exists, never overwritten)")
    else:
        todo.append((s, video, f))

import cv2  # noqa: E402
import ultralytics  # noqa: E402  (late import keeps --help fast)
from pycocotools import mask as M  # noqa: E402
from ultralytics import YOLO, settings  # noqa: E402

if ultralytics.__version__ != ULTRALYTICS:
    sys.exit(f"Stopped: Ultralytics {ultralytics.__version__} installed, {ULTRALYTICS} expected")
settings.update({"sync": False})
model = YOLO(str(weights))
w_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
imgsz = a.imgsz or run_info.get("train_args", {}).get("imgsz", 1088)
args = dict(imgsz=imgsz, conf=a.conf, iou=a.iou, max_det=a.max_det, nms=False if a.nms_free else None, retina_masks=True, agnostic_nms=False,
            device=a.device, batch=1, verbose=False, save=False)
y0, y1 = STRIP[rec]
OUT.mkdir(parents=True, exist_ok=True)

for s, video, f in todo:
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n != SEQ_FRAMES:
        sys.exit(f"Stopped: {video.name} has {n} frames, expected {SEQ_FRAMES}")
    n = min(n, a.frames or n)
    tmp = f.with_suffix(".tmp")
    lat, n_det = [], 0
    with gzip.open(tmp, "wt") as out:
        for i in range(n):
            ok, frame = cap.read()
            if not ok:
                sys.exit(f"Stopped: could not decode frame {i} of {video.name}")
            strip = np.ascontiguousarray(frame[y0:y1])
            t = time.perf_counter()
            r = model.predict(strip, **args)[0]
            lat.append(time.perf_counter() - t)
            dets = []
            if r.masks is not None:
                masks = r.masks.data.cpu().numpy().astype(bool)
                boxes, confs, cls = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()
                for m, b, c, k in zip(masks, boxes, confs, cls):
                    area = int(m.sum())
                    if area == 0:
                        continue
                    ys, xs = np.nonzero(m)
                    enc = M.encode(np.asfortranarray(m.astype(np.uint8)))["counts"].decode("ascii")
                    dets.append([round(float(b[0]), 1), round(float(b[1]) + y0, 1), round(float(b[2]), 1),
                                 round(float(b[3]) + y0, 1), round(float(c), 4), int(k),
                                 round(float(xs.mean()), 1), round(float(ys.mean()) + y0, 1), area, enc])
            n_det += len(dets)
            out.write(json.dumps({"f": i, "dets": dets}, separators=(",", ":")) + "\n")
            if i % 300 == 0:
                print(f"  rec{rec}_seq{s:03d} frame {i}/{n}: {len(dets)} detections, {lat[-1]:.3f} s")
    cap.release()
    tmp.rename(f)
    q = lambda p: round(float(np.percentile(lat, p)), 4)
    meta = {"sequence": f"rec{rec}_seq{s:03d}", "frames": n, "detections": n_det, "date": datetime.now().isoformat(timespec="seconds"),
            "script": "scripts/31_detect_video.py", "run": rel(run), "weights_sha256": w_sha, "ultralytics": ultralytics.__version__,
            "opencv": cv2.__version__, "predict_args": args, "strip_rows": [y0, y1], "mask_shape": [y1 - y0, 1080],
            "columns": ["x1", "y1", "x2", "y2", "conf", "cls", "cx", "cy", "mask_area", "rle_counts"],
            "coordinates": "boxes and centroids in full-resolution portrait pixels (as config/roi.json); RLE in strip pixels",
            "latency_s": {"p50": q(50), "p90": q(90), "p99": q(99), "batch": 1, "device": a.device,
                          "what": "model.predict per frame incl. pre/post-processing, excl. decoding"}}
    f.with_suffix("").with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print(f"Wrote {rel(f)}: {n} frames, {n_det} detections, latency p50 {q(50)} s, p90 {q(90)} s")
