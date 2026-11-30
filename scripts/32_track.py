"""Phase 4 step 2b: run a multi-object tracker over cached detections of consecutive sequences (one clip timeline).

Run:  .venv/bin/python scripts/32_track.py --clip V1                                 ByteTrack defaults, buffer 1 s
      .venv/bin/python scripts/32_track.py --clip V1 --tracker botsort --buffer-s 2
      .venv/bin/python scripts/32_track.py --clip V1 --tracker config/trackers/my.yaml   own config file
      .venv/bin/python scripts/32_track.py --clip V1 --set track_high_thresh=0.4 match_thresh=0.7
      .venv/bin/python scripts/32_track.py --rec 2123 --seqs 63 --suffix _first30       quick check on a short cache
      .venv/bin/python scripts/32_track.py --clip V1 --tracker centroid --set gate_px=10   own centroid tracker
      .venv/bin/python scripts/32_track.py --clip V1 --max-frames 1980 --out-root <scratch>  fast search run (V1 0-33 s)
Input:  data/detections/<detector>/rec<REC>_seq<IDX>.jsonl.gz from scripts/31_detect_video.py (default detector v1)
        tracker config: an Ultralytics name (bytetrack, botsort, tracktrack, ocsort, deepocsort, fasttrack), a yaml path,
        or `centroid` (own tracker, src/tuersteher/tracking.py: mask centroids matched by distance, two-stage, no boxes)
        or `cotracker` (src/tuersteher/cotrack.py: CoTracker3 point tracking predicts each bee's motion, chunks of 16
        frames; reads the raw video as well; weights data/archive/models/cotracker3/scaled_offline.pth)
        or `reid` (src/tuersteher/reidtrack.py, decision 104 attempt A3: BoT-SORT association with per-detection vectors
        from scripts/36m_det_embeddings.py; appearance can veto a match, `--set mode=gate|add|off gate=0.5 w=0.5`)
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
- `centroid` exists because the box trackers switch identity between neighbouring bees whose diagonal boxes overlap
  (V1 diagnosis 21.11., docs/STATUS.md); its settings and reasoning are in src/tuersteher/tracking.py.
- --max-frames and --out-root are for parameter searches: track only the scored window, write outside data/.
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
STRIP = {2123: (700, 1100), 2125: (680, 1120)}   # rows of the cached mask RLE (scripts/31_detect_video.py)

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
ap.add_argument("--reverse", action="store_true", help="track backwards in time (for forward/backward consensus)")
ap.add_argument("--max-frames", type=int, help="track only the first N frames of the timeline (parameter searches)")
ap.add_argument("--out-root", type=Path, help="write under this folder instead of data/tracks (parameter searches)")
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
if test:                                                  # the freeze must exist; the access is logged (testgate)
    from tuersteher import testgate
    testgate.require("32_track.py", f"rec {rec} seq {test}")

import yaml  # noqa: E402
from ultralytics.engine.results import Boxes  # noqa: E402
from ultralytics.trackers.track import TRACKER_MAP  # noqa: E402
from ultralytics.utils import IterableSimpleNamespace  # noqa: E402

tpath = Path(a.tracker)
if a.tracker == "cotracker":
    from tuersteher.cotrack import DEFAULTS as COT_DEFAULTS, CoTrackAssoc  # noqa: E402
    tpath = ROOT / "src/tuersteher/cotrack.py"
    if a.reverse:
        sys.exit("Stopped: --reverse is not supported with --tracker cotracker")
elif a.tracker == "reid":
    from tuersteher import reidtrack as RT  # noqa: E402
    tpath = ROOT / "src/tuersteher/reidtrack.py"
elif a.tracker == "centroid":
    from tuersteher.tracking import DEFAULTS, CentroidTracker  # noqa: E402
    tpath = ROOT / "src/tuersteher/tracking.py"
elif not tpath.suffix:
    import ultralytics
    tpath = Path(ultralytics.__file__).parent / "cfg/trackers" / f"{a.tracker}.yaml"
elif not tpath.is_absolute():
    tpath = ROOT / tpath
if not tpath.exists():
    sys.exit(f"Stopped: tracker config {tpath} not found")
cfg = dict(DEFAULTS) if a.tracker == "centroid" else dict(COT_DEFAULTS) if a.tracker == "cotracker" else \
    dict(RT.DEFAULTS) if a.tracker == "reid" else yaml.safe_load(tpath.read_text())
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
if cfg["tracker_type"] not in ("centroid", "cotracker", "reid") and cfg["tracker_type"] not in TRACKER_MAP:
    sys.exit(f"Stopped: tracker_type {cfg['tracker_type']} unknown; known: {sorted(TRACKER_MAP)}")

det_name = a.dets.name
name = f"{det_name}__{a.tracker if a.tracker in ('centroid', 'cotracker', 'reid') else tpath.stem}_b{a.buffer_s:g}s" + ("_rev" if a.reverse else "") + (f"__{a.tag}" if a.tag else "")
OUT = (a.out_root if a.out_root else ROOT / "data/tracks") / span / name
if OUT.exists():
    sys.exit(f"Stopped: {rel(OUT)} exists and is never overwritten; use --tag for a new run")
if a.max_frames:                                         # a search run needs only the sequences it reaches
    seqs = seqs[:-(-a.max_frames // SEQ_FRAMES)]
files = [(a.dets if a.dets.is_absolute() else ROOT / a.dets) / f"rec{rec}_seq{s:03d}{a.suffix}.jsonl.gz" for s in seqs]
missing = [rel(f) for f in files if not f.exists()]
if missing:
    sys.exit(f"Stopped: detection cache missing: {missing} (scripts/31_detect_video.py)")

import cv2  # noqa: E402

roi = np.array(json.loads((ROOT / "config/roi.json").read_text())["recordings"][str(rec)]["polygon"], np.float32)
own = cfg["tracker_type"] == "centroid"
cot = cfg["tracker_type"] == "cotracker"
if cot:
    cfg["y0"] = STRIP[rec][0]
    tracker = CoTrackAssoc(cfg, ROOT)
    caps = {}

    def strip_rgb(g):
        """The board strip of clip frame g, RGB, read in order from the raw video (one reader per sequence)."""
        s = seqs[g // SEQ_FRAMES]
        if s not in caps:
            caps.clear(); caps[s] = cv2.VideoCapture(str(ROOT / f"data/raw/videos/rec{rec}_seq{s:03d}.mp4"))
        ok, im = caps[s].read()
        if not ok:
            sys.exit(f"Stopped: video rec{rec}_seq{s:03d} ends before frame {g % SEQ_FRAMES}")
        return cv2.cvtColor(im[STRIP[rec][0]:STRIP[rec][1]], cv2.COLOR_BGR2RGB)
elif cfg["tracker_type"] == "reid":
    tracker = RT.make(cfg)
    emb_cache = RT.EmbeddingCache(ROOT, cfg["embeddings"], rec, seqs, SEQ_FRAMES)
else:
    tracker = CentroidTracker(cfg) if own else TRACKER_MAP[cfg["tracker_type"]](args=IterableSimpleNamespace(**cfg))
rows, n_frames, n_dets, recent = [], 0, 0, {}


def add_row(g, tid, k, x=None, y=None):
    dk = recent[g][k]
    cx, cy, area = (dk[6], dk[7], dk[8]) if x is None else (round(x, 1), round(y, 1), dk[8])   # own tracker: kept position
    inside = int(cv2.pointPolygonTest(roi, (float(cx), float(cy)), False) >= 0)
    rows.append([g, seqs[g // SEQ_FRAMES], g % SEQ_FRAMES, tid, k, round(float(dk[4]), 4), cx, cy, area, inside])


def frames():
    n = 0
    for i, (s, f) in enumerate(zip(seqs, files)):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                d = json.loads(line)
                g = i * SEQ_FRAMES + d["f"]
                if a.max_frames and g >= a.max_frames:
                    return
                if g != n:
                    sys.exit(f"Stopped: {f.name} frame {d['f']} breaks the timeline (expected clip frame {n})")
                n += 1
                yield g, d["dets"]


stream = list(frames())[::-1] if a.reverse else frames()      # --reverse: track backwards in time (offline video)
g_of = {}
for step, (g, dets) in enumerate(stream):
    n_frames += 1
    n_dets += len(dets)
    recent[g] = dets
    g_of[step] = g
    recent.pop(g + 30 if a.reverse else g - 30, None)           # rows held back by a tentative track are < min_hits frames old
    if cot:                                                    # CoTracker3 association: rows arrive per chunk
        for gg, tid, k in tracker.push(g, strip_rgb(g), dets):
            add_row(gg, tid, k)
        continue
    if own:                                                    # the own tracker counts frames by processing step
        D = np.array([[x[6], x[7], x[4], x[8]] for x in dets], np.float32).reshape(-1, 4)
        rl = [{"size": [STRIP[rec][1] - STRIP[rec][0], 1080], "counts": x[9].encode("ascii")} for x in dets] \
            if cfg["assoc"] == "mask" else None
        for st, tid, k, xx, yy in tracker.update(step, D, rl):
            add_row(g_of[st], tid, k, xx, yy)
        continue
    data = np.array([x[:6] for x in dets], np.float32).reshape(-1, 6)
    if cfg["tracker_type"] == "reid":
        out = tracker.update(Boxes(data, (1920, 1080)), None, emb_cache.frame(g, len(dets)))
    else:
        out = tracker.update(Boxes(data, (1920, 1080)))
    for t in out:
        add_row(g, int(t[4]), int(t[-1]))
if cot:
    for gg, tid, k in tracker.flush():
        add_row(gg, tid, k)
    cfg.pop("y0", None)
rows.sort(key=lambda r: (r[0], r[3]))

OUT.mkdir(parents=True)
with gzip.open(OUT / "tracks.csv.gz", "wt", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["frame", "seq", "seq_frame", "track_id", "det", "conf", "cx", "cy", "area", "on_board"])
    w.writerows(rows)
ids = {r[3] for r in rows}
meta = {"span": span, "rec": rec, "seqs": seqs, "frames": n_frames, "fps": FPS, "detections_in": n_dets,
        "track_rows": len(rows), "tracks": len(ids), "date": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/32_track.py", "tracker_file": rel(tpath), "tracker_config": cfg, "buffer_s": a.buffer_s,
        "max_frames": a.max_frames, "reverse": a.reverse,
        "detections": rel(files[0].parent), "detection_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in files},
        "on_board": "mask centroid inside config/roi.json v1 polygon (policy rule 2)"}
(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
print(f"Wrote {rel(OUT)}/tracks.csv.gz: {n_frames} frames, {len(ids)} track ids, {len(rows)} rows")
