"""Phase 4 step 2b: run a multi-object tracker over cached detections of consecutive sequences (one clip timeline).

Run:  .venv/bin/python scripts/32_track.py --clip V1                                 ByteTrack defaults, buffer 1 s
      .venv/bin/python scripts/32_track.py --clip V1 --tracker botsort --buffer-s 2
      .venv/bin/python scripts/32_track.py --clip V1 --tracker config/trackers/my.yaml   own config file
      .venv/bin/python scripts/32_track.py --clip V1 --set track_high_thresh=0.4 match_thresh=0.7
      .venv/bin/python scripts/32_track.py --rec 2123 --seqs 63 --suffix _first30       quick check on a short cache
Input:  data/detections/<detector>/rec<REC>_seq<IDX>.jsonl.gz from scripts/31_detect_video.py (default detector v1)
        tracker config: an Ultralytics name (bytetrack, botsort, tracktrack, ocsort, deepocsort, fasttrack) or a yaml path
        config/roi.json (ROI v1: on board = mask centroid inside the polygon, policy rule 2)
Output: data/tracks/<clip or rec_seqs>/<detector>__<tracker>[__<tag>]/tracks.csv.gz   one row per track and frame:
          frame (clip frame, 0 = first frame of the first sequence), seq, seq_frame, track_id, det (index into that
          frame's cached detections), conf, cx, cy (mask centroid, full-resolution pixels), area, on_board (0/1)
        .../meta.json   tracker config as used, inputs and their hashes, counts
        Derived from dataset frames: stays in data/ (git-ignored). An existing output folder is never overwritten.

Why this way:
- Replays cached detections (no model run), so the tracker x detector grid (Phase 4 step 4) costs seconds per setting.
- The detections go into the tracker as Ultralytics `Boxes`, the same object `model.track()` hands it, so the result
  equals the built-in tracking mode; the tracker only sees boxes and scores (no ReID, no image).
- Camera is fixed (max 0.7 px shift, config/roi.json): global motion compensation is switched off (gmc_method none).
- Buffers in seconds (decision 67): track_buffer = round(buffer_s x 59.94). In Ultralytics 8.4.208 track_buffer counts
  frames with no frame-rate scaling, so the default 30 is only 0.5 s at our 59.94 fps.
- Consecutive sequences of one recording are one timeline (frame-contiguous, src/tuersteher/data.py); never across
  recordings. Test sequences are refused before the freeze, as in scripts/31_detect_video.py.
- The tracker only links detections; on-board runs, flicker smoothing, re-linking, crowd rule and D5 are applied
  afterwards to these rows by the stay extraction, so every one of them can be changed without re-tracking.
"""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEQ_FRAMES = 1800
FPS = 59.94

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--clip", help="clip id from config/gt_clips_v1.json (e.g. V1, V2)")
ap.add_argument("--rec", type=int, choices=[2123, 2125], help="recording (with --seqs)")
ap.add_argument("--seqs", type=int, nargs="+", help="consecutive sequence indices (with --rec)")
ap.add_argument("--dets", type=Path, default=ROOT / "data/detections/y26s_l12_n40_s0", help="detection cache folder (default detector v1)")
ap.add_argument("--suffix", default="", help="cache file suffix, e.g. _first30 from a 31_detect_video.py --frames run")
ap.add_argument("--tracker", default="bytetrack", help="Ultralytics tracker name or yaml path (default bytetrack)")
ap.add_argument("--buffer-s", type=float, default=1.0, help="keep lost tracks this many seconds (default 1.0)")
ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override tracker config values")
ap.add_argument("--tag", help="extra name part for the output folder")
ap.add_argument("--final-test", action="store_true", help="allow test sequences (only after the freeze)")
a = ap.parse_args()

rel = lambda p: str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
if a.clip:
    clips = {c["id"]: c for c in json.loads((ROOT / "config/gt_clips_v1.json").read_text())["clips"]}
    if a.clip not in clips:
        sys.exit(f"Stopped: unknown clip {a.clip}; known: {sorted(clips)}")
    rec, seqs = clips[a.clip]["rec"], clips[a.clip]["seqs"]
    span = f"{a.clip}_rec{rec}_seq{seqs[0]:03d}-{seqs[-1]:03d}"
elif a.rec and a.seqs:
    rec, seqs = a.rec, a.seqs
    span = f"rec{rec}_seq{seqs[0]:03d}-{seqs[-1]:03d}"
else:
    sys.exit("Stopped: give --clip or --rec with --seqs")
if seqs != list(range(seqs[0], seqs[0] + len(seqs))):
    sys.exit(f"Stopped: sequences must be consecutive (one timeline): {seqs}")
blocks = json.loads((ROOT / "splits/split_v1.json").read_text())["blocks_rec2123"]
test = [s for s in seqs if rec == 2125 or s in blocks["test"]]
if test and not a.final_test:
    sys.exit(f"Stopped: rec {rec} seq {test} are test sequences; tracked only after the freeze (needs --final-test)")

import yaml  # noqa: E402
from ultralytics.engine.results import Boxes  # noqa: E402
from ultralytics.trackers.track import TRACKER_MAP  # noqa: E402
from ultralytics.utils import IterableSimpleNamespace  # noqa: E402

tpath = Path(a.tracker)
if not tpath.suffix:
    import ultralytics
    tpath = Path(ultralytics.__file__).parent / "cfg/trackers" / f"{a.tracker}.yaml"
elif not tpath.is_absolute():
    tpath = ROOT / tpath
if not tpath.exists():
    sys.exit(f"Stopped: tracker config {tpath} not found")
cfg = yaml.safe_load(tpath.read_text())
cfg["track_buffer"] = int(round(a.buffer_s * FPS))
if "gmc_method" in cfg:
    cfg["gmc_method"] = "none"
for kv in a.set:
    k, v = kv.split("=", 1)
    if k not in cfg:
        sys.exit(f"Stopped: {k} is not a key of {tpath.name}: {sorted(cfg)}")
    cfg[k] = yaml.safe_load(v)
if cfg.get("with_reid"):
    sys.exit("Stopped: ReID needs image features; the cache holds boxes only")
if cfg["tracker_type"] not in TRACKER_MAP:
    sys.exit(f"Stopped: tracker_type {cfg['tracker_type']} unknown; known: {sorted(TRACKER_MAP)}")

det_name = a.dets.name
name = f"{det_name}__{tpath.stem}_b{a.buffer_s:g}s" + (f"__{a.tag}" if a.tag else "")
OUT = ROOT / "data/tracks" / span / name
if OUT.exists():
    sys.exit(f"Stopped: {rel(OUT)} exists and is never overwritten; use --tag for a new run")
files = [(a.dets if a.dets.is_absolute() else ROOT / a.dets) / f"rec{rec}_seq{s:03d}{a.suffix}.jsonl.gz" for s in seqs]
missing = [rel(f) for f in files if not f.exists()]
if missing:
    sys.exit(f"Stopped: detection cache missing: {missing} (scripts/31_detect_video.py)")

import cv2  # noqa: E402

roi = np.array(json.loads((ROOT / "config/roi.json").read_text())["recordings"][str(rec)]["polygon"], np.float32)
tracker = TRACKER_MAP[cfg["tracker_type"]](args=IterableSimpleNamespace(**cfg))
rows, n_frames, n_dets = [], 0, 0
for i, (s, f) in enumerate(zip(seqs, files)):
    with gzip.open(f, "rt") as fh:
        for line in fh:
            d = json.loads(line)
            g = i * SEQ_FRAMES + d["f"]
            if g != n_frames:
                sys.exit(f"Stopped: {f.name} frame {d['f']} breaks the timeline (expected clip frame {n_frames})")
            n_frames += 1
            dets = d["dets"]
            n_dets += len(dets)
            data = np.array([x[:6] for x in dets], np.float32).reshape(-1, 6)
            out = tracker.update(Boxes(data, (1920, 1080)))
            for t in out:
                tid, k = int(t[4]), int(t[-1])
                cx, cy, area = dets[k][6], dets[k][7], dets[k][8]
                inside = int(cv2.pointPolygonTest(roi, (float(cx), float(cy)), False) >= 0)
                rows.append([g, s, d["f"], tid, k, round(float(dets[k][4]), 4), cx, cy, area, inside])

OUT.mkdir(parents=True)
with gzip.open(OUT / "tracks.csv.gz", "wt", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["frame", "seq", "seq_frame", "track_id", "det", "conf", "cx", "cy", "area", "on_board"])
    w.writerows(rows)
ids = {r[3] for r in rows}
meta = {"span": span, "rec": rec, "seqs": seqs, "frames": n_frames, "fps": FPS, "detections_in": n_dets,
        "track_rows": len(rows), "tracks": len(ids), "date": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/32_track.py", "tracker_file": rel(tpath), "tracker_config": cfg, "buffer_s": a.buffer_s,
        "detections": rel(files[0].parent), "detection_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in files},
        "on_board": "mask centroid inside config/roi.json v1 polygon (policy rule 2)"}
(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
print(f"Wrote {rel(OUT)}/tracks.csv.gz: {n_frames} frames, {len(ids)} track ids, {len(rows)} rows")
