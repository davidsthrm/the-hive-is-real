"""Phase 4: click the stay ground truth of the GT clips, one bee at a time (local web app in your browser).

Run:  .venv/bin/python scripts/30_stay_clicker.py                 start page: every clip of config/gt_clips_v2.json + progress
      .venv/bin/python scripts/30_stay_clicker.py --clip V1       open one clip directly
      .venv/bin/python scripts/30_stay_clicker.py --self-test     frame exactness + API checks in a temp folder, no browser
      Opens the page on the first free port from 8765 (other local programs are skipped; the terminal prints the URL).
      Stop with Ctrl+C: every bee is saved the moment it is finished. One clicker at a time (a second start is refused,
      and a lock file next to each open CSV guards it).
How to click: docs/stay_protocol_v1.md (the sidebar also says what to do next).
Input:  config/gt_clips_v2.json (which clips, decisions 69, 78; v1 kept for lineage), splits/split_v1.json (checked: val clips lie in val blocks,
        test clips in test blocks or rec 2125), data/raw/videos/rec<REC>_seq<IDX>.mp4 (consecutive sequences of ONE
        recording = one timeline), config/roi.json (ROI v1, drawn for orientation), scripts/30_stay_clicker.html (the page).
Output: val clips:  data/ground_truth/stays_<id>_rec<REC>_seq<A>-<B>[_pass2].csv (+ .meta.json, + .log.jsonl = append-only
                    audit trail of every mark, end, change, delete and done)
        test clips: data/ground_truth/test/stays_<id>_rec<REC>_seq<A>-<B>.csv (+ .meta.json); no script or agent reads
        this folder before the freeze, only the one-time test scoring (decision 69).
        CSV: one row per stay (start/end frame and point, type, censoring, flags, waypoints); meta: clip, window,
        protocol, versions, clicking time per session, furthest frame reached, done flag.
        Track ground truth never leaves the Mac (git-ignored data/; the server listens on 127.0.0.1 only).

Why this way:
- A local server decodes every frame with the pinned OpenCV (decision 53) and sends it to the page by frame index, so the
  frame numbers in the CSV are the frames the tracker sees. A page that played the MP4 itself (e.g. GitHub Pages) would
  use the browser's decoder, and HTML5 video cannot step to an exact frame. --self-test checks the frames against a
  sequential decode, across sequence boundaries.
- Frames only, no model output (lecture S.46: the GT must not inherit the tracker's errors).
- One bee at a time (decision 68): click a bee, follow it in a spotlight (clicks become waypoints), mark its last frame
  on the board, back to the next bee; every logged bee carries a numbered dot, so bees without a dot are still to do.
- Clips come only from the versioned registry, so the GT clips cannot drift from the plan; the split check makes a val
  clip in a test block impossible.
- The server, not the page, checks every stay against protocol v1 and derives censoring and duration:
  clip_start only at the first frame of the window, clip_end only at the last. Duration = (end - start + 1) / fps.
- The blind second pass (V1b, 10 s of V1) loads only its own file and opens only after V1 is marked done (S.206-212).
- config/gt_clips_v2.json (decision 78): V1 scored on 0-30 s (eval_until_s), test clips 60 s; v1 stays for lineage.
"""
import argparse
import csv
import datetime as dt
import json
import os
import subprocess
import sys
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / "data/raw/videos"
OUT_DIR = ROOT / "data/ground_truth"
REGISTRY = ROOT / "config/gt_clips_v2.json"   # v1 (decision 69) superseded by v2 (decision 78)
TRAIN_REGISTRY = ROOT / "config/train_tracks_v1.json"   # train-only track windows (decision 84), shown below the GT clips
PAGE = Path(__file__).with_suffix(".html")
PROTOCOL = "docs/stay_protocol_v1.md"
SEQ_FRAMES = 1800
COL_X = [0, 270, 405, 540, 675, 810, 1080]   # search columns (decision 80): outer 270 px, the crowded middle in 135-px halves


def cols_of(meta, first):
    """Search progress per column; a 4-column record (first layout) is mapped onto the 6 columns."""
    old = meta.get("scanned_cols")
    if old and len(old) == 4:
        old = [old[0], old[1], old[1], old[2], old[2], old[3]]
    return old if old and len(old) == len(COL_X) - 1 else [first] * (len(COL_X) - 1)

START_TYPES = {"landed": "no", "from_hive": "no", "climbed_on_front": "no", "image_border": "image_border",
               "from_crowd": "crowd", "clip_start": "clip_start"}          # type -> start_censored
END_TYPES = {"flew_off": "no", "walked_off_front": "no", "entered_hive": "no", "image_border": "yes",
             "into_crowd": "yes", "lost": "yes", "clip_end": "yes"}          # type -> end_censored
FLAGS = ("wasp", "unsure")
COLUMNS = ["stay_id", "start_frame", "start_seq", "start_seq_frame", "start_t_s", "start_x", "start_y", "start_type",
           "start_censored", "end_frame", "end_seq", "end_seq_frame", "end_t_s", "end_x", "end_y", "end_type",
           "end_censored", "duration_s", "flags", "start_in_roi", "end_in_roi", "waypoints", "status"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", help="open this clip id directly (default: the start page)")
    ap.add_argument("--port", type=int, default=8765, help="first port to try (default 8765)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    ap.add_argument("--registry", type=Path, nargs="+", default=[REGISTRY, TRAIN_REGISTRY],
                    help="clip registries, shown in this order (default config/gt_clips_v2.json config/train_tracks_v1.json)")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="output folder (default data/ground_truth)")
    ap.add_argument("--self-test", action="store_true", help="check frame access and the API in a temp folder")
    return ap.parse_args(argv)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- registry
def load_registry(path, split_path=ROOT / "splits/split_v1.json"):
    """Clips of the registry, each checked against the frozen split. Exits on any violation."""
    reg = json.loads(Path(path).read_text())
    blocks = json.loads(split_path.read_text())["blocks_rec2123"]

    def runs(seqs):  # contiguous runs of a block list
        out, cur = [], [seqs[0]]
        for s in seqs[1:]:
            cur = cur + [s] if s == cur[-1] + 1 else (out.append(cur) or [s])
        return out + [cur]

    clips = OrderedDict()
    for c in sorted(reg["clips"], key=lambda c: c["order"]):
        seqs = c["seqs"]
        if seqs != list(range(seqs[0], seqs[0] + len(seqs))):
            sys.exit(f"{c['id']}: sequences must be consecutive (one recording, never concatenated across): {seqs}")
        if c["rec"] == 2125:
            ok = c["role"] == "test"
        else:
            ok = any(set(seqs) <= set(r) for r in runs(blocks[c["role"]]))
        if not ok:
            sys.exit(f"{c['id']}: {c['role']} clip rec {c['rec']} seq {seqs} is not inside one {c['role']} block of split_v1")
        c = dict(c, **{"pass": c.get("pass", 1)})
        ws = c.get("window_seqs", seqs)
        c["window"] = [(ws[0] - seqs[0]) * SEQ_FRAMES, (ws[-1] - seqs[0] + 1) * SEQ_FRAMES - 1]
        if "window_s" in c:                    # a part of the clip in seconds (v2: the 10-s blind window)
            c["window"] = [int(round(c["window_s"][0] * 59.94)), int(round(c["window_s"][1] * 59.94)) - 1]
        # only the first eval_until_s seconds are scored (v2: V1 0-30 s); the window itself may be clicked further
        c["eval_end"] = (min(c["window"][1], c["window"][0] + int(round(c["eval_until_s"] * 59.94)) - 1)
                         if "eval_until_s" in c else c["window"][1])
        c["name"] = f"{c['id']}_rec{c['rec']}_seq{seqs[0]:03d}-{seqs[-1]:03d}" + ("_pass2" if c["pass"] == 2 else "")
        c["registry"] = str(Path(path).resolve().relative_to(ROOT)) if Path(path).resolve().is_relative_to(ROOT) else str(path)
        # train windows (decision 84): only the bees present in the first frame are marked; newcomers are not searched
        c["search_new"] = c["role"] != "train"
        clips[c["id"]] = c
    return reg, clips


def load_registries(paths):
    """Several registries in one start page (GT clips first, then the train windows); clip ids must be unique."""
    clips = OrderedDict()
    for p in paths:
        _, cs = load_registry(p)
        for cid, c in cs.items():
            if cid in clips:
                sys.exit(f"clip id {cid} appears in {clips[cid]['registry']} and {c['registry']}")
            clips[cid] = c
    return clips


# ---------------------------------------------------------------- frames
class Clip:
    """Consecutive sequences of one recording as one frame-exact timeline; returns the cropped board strip (BGR)."""

    def __init__(self, rec, seqs, crop, cache_frames=150, jpg_frames=8000):
        import cv2
        self.cv2 = cv2
        self.rec, self.seqs, self.crop = rec, list(seqs), crop
        self.paths = [VIDEOS / f"rec{rec}_seq{s:03d}.mp4" for s in self.seqs]
        self.caps, self.pos = [], []
        for p in self.paths:
            if not p.exists():
                raise FileNotFoundError(f"missing video {p.relative_to(ROOT)} (scripts/02_download_sequences.py)")
            cap = cv2.VideoCapture(str(p))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if n != SEQ_FRAMES:
                raise ValueError(f"{p.name}: {n} frames, expected {SEQ_FRAMES}")
            self.caps.append(cap)
            self.pos.append(0)
        self.fps = self.caps[0].get(cv2.CAP_PROP_FPS)
        self.n = SEQ_FRAMES * len(self.seqs)
        self.cache, self.jpg = OrderedDict(), OrderedDict()
        self.cache_frames, self.jpg_frames = cache_frames, jpg_frames
        self.lock = threading.Lock()
        self.preloaded, self.preload_total, self._stop = 0, 0, threading.Event()

    def encode(self, img):
        ok, buf = self.cv2.imencode(".jpg", img, [self.cv2.IMWRITE_JPEG_QUALITY, 90])
        return buf.tobytes()

    def preload(self, first, last):
        """Decode the whole window once, in order, into JPEGs (own readers, no seeking): playback then never waits
        for the decoder. About 7 ms per frame, so a 90-120 s clip is ready after 40-60 s; ~0.5-0.7 GB in memory."""
        self._stop.clear()
        self.preload_total, self.preloaded = last - first + 1, 0

        def run():
            caps = {}
            for g in range(first, last + 1):
                if self._stop.is_set():
                    return
                i, _, local = self.locate(g)
                if i not in caps:
                    caps[i] = self.cv2.VideoCapture(str(self.paths[i]))
                    caps[i].set(self.cv2.CAP_PROP_POS_FRAMES, local)
                ok, frame = caps[i].read()
                if not ok:
                    return
                with self.lock:
                    have = g in self.jpg
                if not have:
                    data = self.encode(frame[self.crop[0]:self.crop[1]])
                    with self.lock:
                        self.jpg[g] = data
                self.preloaded += 1
        threading.Thread(target=run, daemon=True).start()

    def locate(self, g):
        i, local = divmod(int(g), SEQ_FRAMES)
        return i, self.seqs[i], local

    def get(self, g):
        g = int(g)
        with self.lock:
            if g in self.cache:
                self.cache.move_to_end(g)
                return self.cache[g]
            i, _, local = self.locate(g)
            cap = self.caps[i]
            if not (self.pos[i] <= local <= self.pos[i] + 90):  # far jump: seek; near: decode forward
                cap.set(self.cv2.CAP_PROP_POS_FRAMES, local)
                self.pos[i] = local
            while self.pos[i] < local:
                cap.grab()
                self.pos[i] += 1
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"could not decode frame {local} of {self.paths[i].name}")
            self.pos[i] = local + 1
            img = frame[self.crop[0]:self.crop[1]].copy()
            self.cache[g] = img
            if len(self.cache) > self.cache_frames:
                self.cache.popitem(last=False)
            return img

    def jpeg(self, g):
        g = int(g)
        with self.lock:
            if g in self.jpg:
                return self.jpg[g]
        data = self.encode(self.get(g))
        with self.lock:
            self.jpg[g] = data
            if len(self.jpg) > self.jpg_frames:
                self.jpg.popitem(last=False)
        return data

    def drop_cache(self):
        self._stop.set()
        self.preloaded = 0
        with self.lock:
            self.cache.clear()
            self.jpg.clear()


# ---------------------------------------------------------------- stay log
class StayError(ValueError):
    pass


class StayLog:
    """The stays of one clip and pass; checked by protocol v1 and saved atomically after every change."""

    def __init__(self, csv_path, meta_path, meta, clip, roi, window):
        self.csv_path, self.meta_path, self.meta = csv_path, meta_path, meta
        self.clip, self.roi = clip, np.array(roi, dtype=np.float32)
        self.first, self.last = window
        # the tool ends at the scored window (decision 79): "still there at the end" = still there at eval_end
        self.eval_end = int(meta.get("eval_end_frame", self.last))
        self.stays = {}
        self.lock = threading.Lock()
        if csv_path.exists():
            with open(csv_path, newline="") as f:
                for r in csv.DictReader(f):
                    s = self._from_row(r)
                    self.stays[s["stay_id"]] = s
        old = read_meta(meta_path)
        if old:
            for k in ("rec", "seqs", "pass", "window_frames"):
                if old.get(k) != meta.get(k):
                    raise SystemExit(f"{meta_path.name}: {k} = {old.get(k)} differs from the registry ({meta.get(k)})")
            for k in ("sessions", "done", "furthest_frame", "scanned_frame"):
                if k in old:
                    self.meta[k] = old[k]
        self.meta.setdefault("sessions", [])
        self.meta.setdefault("done", False)
        self.meta.setdefault("furthest_frame", self.first)
        self.meta.setdefault("scanned_frame", self.first)   # searched for new bees up to here (playing/stepping while marking)
        self.meta["sessions"].append({"start_utc": now(), "active_s": 0, "n_stays_after": len(self.stays)})

    @staticmethod
    def _from_row(r):
        s = dict(r)
        for k in ("stay_id", "start_frame", "start_seq", "start_seq_frame", "start_x", "start_y", "end_frame", "end_seq",
                  "end_seq_frame", "end_x", "end_y", "start_in_roi", "end_in_roi"):
            s[k] = int(r[k]) if r.get(k, "") != "" else None
        s["status"] = r.get("status") or "done"
        s["flags"] = [f for f in r["flags"].split(";") if f]
        s["waypoints"] = [[int(v) for v in w.split(":")] for w in r.get("waypoints", "").split(";") if w]
        return s

    def in_roi(self, x, y):
        import cv2
        return int(cv2.pointPolygonTest(self.roi, (float(x), float(y)), False) >= 0)

    def _point(self, prefix, p, types):
        try:
            g, x, y, kind = int(p["frame"]), float(p["x"]), float(p["y"]), p["type"]
        except (KeyError, TypeError, ValueError):
            raise StayError(f"{prefix}: needs frame, x, y, type")
        if not self.first <= g <= self.last:
            raise StayError(f"{prefix} frame {g} outside the window {self.first}-{self.last}")
        if kind not in types:
            raise StayError(f"{prefix} type {kind!r} unknown")
        _, seq, local = self.clip.locate(g)
        return {f"{prefix}_frame": g, f"{prefix}_seq": seq, f"{prefix}_seq_frame": local,
                f"{prefix}_t_s": f"{g / self.clip.fps:.3f}", f"{prefix}_x": int(round(x)), f"{prefix}_y": int(round(y)),
                f"{prefix}_type": kind, f"{prefix}_in_roi": self.in_roi(x, y)}

    def make(self, payload):
        """Check one stay from the page against protocol v1; returns the CSV row (dict).
        Without "end" the stay is open: marked, not yet followed to its end (status open, end columns empty)."""
        st = self._point("start", payload.get("start") or {}, START_TYPES)
        if (st["start_type"] == "clip_start") != (st["start_frame"] == self.first):
            raise StayError("clip_start is the type of, and only of, a stay starting at the first frame of the window")
        flags = [f for f in FLAGS if f in (payload.get("flags") or [])]
        if payload.get("end") is None:
            wps = sorted({int(w[0]): [int(w[0]), int(round(w[1])), int(round(w[2]))] for w in payload.get("waypoints") or []
                          if st["start_frame"] < int(w[0]) <= self.last}.values())
            empty = {k: None for k in COLUMNS if k.startswith("end_")}
            return {**st, **empty, "start_censored": START_TYPES[st["start_type"]], "duration_s": None, "flags": flags,
                    "waypoints": wps, "status": "open"}
        en = self._point("end", payload.get("end") or {}, END_TYPES)
        if en["end_frame"] < st["start_frame"]:
            raise StayError("end frame is before the start frame")
        if en["end_type"] == "clip_end" and en["end_frame"] not in (self.eval_end, self.last):
            raise StayError("clip_end is only for a bee still there at the end of the scored window")
        if en["end_frame"] == self.last and en["end_type"] != "clip_end":
            raise StayError("a stay ending at the last frame of the clip is clip_end")
        wps = sorted({int(w[0]): [int(w[0]), int(round(w[1])), int(round(w[2]))] for w in payload.get("waypoints") or []
                      if st["start_frame"] < int(w[0]) < en["end_frame"]}.values())
        return {**st, **en, "start_censored": START_TYPES[st["start_type"]], "end_censored": END_TYPES[en["end_type"]],
                "duration_s": f"{(en['end_frame'] - st['start_frame'] + 1) / self.clip.fps:.3f}", "flags": flags,
                "waypoints": wps, "status": "done"}

    def put(self, payload):
        row = self.make(payload)
        with self.lock:
            sid = payload.get("stay_id")
            if sid is None:
                sid = max(self.stays, default=0) + 1
                action = "mark"
            elif int(sid) not in self.stays:
                raise StayError(f"stay {sid} does not exist")
            else:
                old = self.stays[int(sid)]
                action = ("resume" if old["status"] == "done" and row["status"] == "open" else
                          "end" if old["status"] == "open" and row["status"] == "done" else
                          "fix_end" if row["status"] == "done" and (old["end_frame"], old["end_type"]) != (row["end_frame"], row["end_type"])
                          else "update")
            row["stay_id"] = int(sid)
            self.stays[row["stay_id"]] = row
            self.save()
            self.log(action, row)
        return row

    def delete(self, sid):
        with self.lock:
            row = self.stays.pop(int(sid), None)
            if row is None:
                raise StayError(f"stay {sid} does not exist")
            self.save()
            self.log("delete", row)

    @property
    def log_path(self):
        return self.csv_path.with_suffix(".log.jsonl")

    def log(self, action, row=None):
        """Append-only audit trail: one JSON line per mark, end, change, delete or done (never rewritten)."""
        e = {"utc": now(), "action": action}
        if row is not None:
            e.update({k: row.get(k) for k in ("stay_id", "status", "start_frame", "start_type", "end_frame", "end_type",
                                              "duration_s", "flags")})
            e["n_waypoints"] = len(row.get("waypoints") or [])
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(e) + "\n")

    def recent(self, n=50):
        if not self.log_path.exists():
            return []
        return [json.loads(l) for l in self.log_path.read_text().splitlines()[-n:] if l.strip()]

    def scanned(self):
        """Searched for new bees up to here: whole-width playing, or the slowest of the 4 columns (column mode)."""
        cols = self.meta.get("scanned_cols")
        return max(int(self.meta.get("scanned_frame", self.first)), min(cols_of(self.meta, self.first)) if cols else self.first)

    def heartbeat(self, seconds=0, frame=None, scanned=None, scanned_cols=None):
        with self.lock:
            self.meta["sessions"][-1]["active_s"] += max(0.0, min(float(seconds), 120.0))
            if frame is not None and self.first <= int(frame) <= self.last:
                self.meta["furthest_frame"] = max(int(self.meta["furthest_frame"]), int(frame))
            if scanned is not None and self.first <= int(scanned) <= self.last:
                self.meta["scanned_frame"] = max(int(self.meta["scanned_frame"]), int(scanned))
            if scanned_cols and len(scanned_cols) == len(COL_X) - 1:
                old = cols_of(self.meta, self.first)
                self.meta["scanned_cols"] = [max(int(o), min(max(int(n), self.first), self.last)) for o, n in zip(old, scanned_cols)]
            self.save_meta()

    def checks(self, near_px=8):
        """Quality checks before "done": blocking = marked bees not followed to their end; warnings = possible double
        marks (two bees clicked within near_px in the same frame), points outside the ROI, unsure flags left,
        clip not played to its end. Warnings are shown and confirmed, never fixed silently."""
        stays = list(self.stays.values())
        blocking, warnings = [], []
        n_open = [s["stay_id"] for s in stays if s["status"] == "open"]
        if n_open:
            blocking.append(f"{len(n_open)} marked bee(s) not followed to their end: #" + ", #".join(map(str, n_open[:12])))
        pts = {}
        for s in stays:
            clicks = [(s["start_frame"], s["start_x"], s["start_y"])] + [tuple(w) for w in s["waypoints"]]
            if s["status"] == "done":
                clicks.append((s["end_frame"], s["end_x"], s["end_y"]))
            for f, x, y in clicks:
                pts.setdefault(f, []).append((s["stay_id"], x, y))
        dup = set()
        for f, lst in pts.items():
            for i in range(len(lst)):
                for j in range(i + 1, len(lst)):
                    a, b = lst[i], lst[j]
                    if a[0] != b[0] and (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2 <= near_px ** 2:
                        dup.add(tuple(sorted((a[0], b[0]))))
        if dup:
            warnings.append(f"{len(dup)} possible double mark(s) (two bees clicked within {near_px} px in the same frame): "
                            + ", ".join(f"#{a}/#{b}" for a, b in sorted(dup)[:12]))
        out = [s["stay_id"] for s in stays if s["start_in_roi"] == 0 or s.get("end_in_roi") == 0]
        if out:
            warnings.append(f"{len(out)} bee(s) with a start or end point outside the blue line: #" + ", #".join(map(str, out[:12])))
        uns = [s["stay_id"] for s in stays if "unsure" in s["flags"]]
        if uns:
            warnings.append(f"{len(uns)} bee(s) flagged unsure (scored separately): #" + ", #".join(map(str, uns[:12])))
        end = int(self.meta.get("eval_end_frame", self.last))
        if self.meta.get("role") != "train" and self.scanned() < end - 1:
            warnings.append(f"new bees were searched only up to {(self.scanned() - self.first) / self.clip.fps:.0f} s "
                            f"of {(end - self.first + 1) / self.clip.fps:.0f} s (play on while marking, then the check pass)")
        return {"blocking": blocking, "warnings": warnings, "n_stays": len(stays), "n_open": len(n_open)}

    def set_done(self, done):
        n_open = sum(s["status"] == "open" for s in self.stays.values())
        if done and n_open:
            raise StayError(f"{n_open} marked bee(s) are not followed to their end yet")
        with self.lock:
            self.meta["done"] = bool(done)
            self.meta["done_utc"] = now() if done else None
            self.save_meta()
            self.log("done" if done else "reopen")

    def save(self):
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.csv_path.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            for s in sorted(self.stays.values(), key=lambda s: (s["start_frame"], s["stay_id"])):
                w.writerow({**{k: "" if s[k] is None else s[k] for k in COLUMNS}, "flags": ";".join(s["flags"]),
                            "waypoints": ";".join(":".join(map(str, p)) for p in s["waypoints"])})
        os.replace(tmp, self.csv_path)
        self.save_meta()

    def save_meta(self):
        self.meta["n_stays"] = len(self.stays)
        self.meta["n_open"] = sum(s["status"] == "open" for s in self.stays.values())
        self.meta["updated_utc"] = now()
        self.meta["sessions"][-1]["n_stays_after"] = len(self.stays)
        self.meta["sessions"][-1]["active_s"] = round(self.meta["sessions"][-1]["active_s"], 1)
        self.meta_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.meta, indent=1))
        os.replace(tmp, self.meta_path)


def read_meta(path):
    return json.loads(path.read_text()) if path.exists() else None


# ---------------------------------------------------------------- all clips
class Store:
    """The registry's clips; a clip's video and stay log are opened on first use, one CSV lock per open clip."""

    def __init__(self, clips, out):
        self.clips, self.out = clips, Path(out)
        self.logs, self.locks = {}, []
        self.lock = threading.Lock()
        self.active = None
        rois = json.loads((ROOT / "config/roi.json").read_text())["recordings"]
        self.roi = {int(k): v["polygon"] for k, v in rois.items()}

    def paths(self, c):
        folder = self.out / ("test" if c["role"] == "test" else "")
        return folder / f"stays_{c['name']}.csv", folder / f"stays_{c['name']}.meta.json"

    def available(self, c):
        """(ok, why): the blind pass opens only after its first pass is marked done."""
        if "after" in c:
            meta = read_meta(self.paths(self.clips[c["after"]])[1]) or {}
            if not meta.get("done"):
                return False, f"opens after {c['after']} is marked done (and best on another day)"
        return True, ""

    def summary(self):
        out = []
        for cid, c in self.clips.items():
            csv_path, meta_path = self.paths(c)
            meta = read_meta(meta_path) or {}
            ok, why = self.available(c)
            n = (c["eval_end"] - c["window"][0] + 1)          # the scored part
            cols = meta.get("scanned_cols")
            sc = max(meta.get("scanned_frame", c["window"][0]), min(cols_of(meta, c["window"][0])) if cols else c["window"][0])
            out.append({"id": cid, "role": c["role"], "rec": c["rec"], "seqs": c["seqs"], "light": c["light"],
                        "pass": c["pass"], "why": c["why"], "seconds": round(n / 59.94, 1),
                        "window_seqs": c.get("window_seqs"), "available": ok, "locked_why": why,
                        "n_stays": meta.get("n_stays", 0), "n_open": meta.get("n_open", 0), "done": meta.get("done", False),
                        "active_min": round(sum(s.get("active_s", 0) for s in meta.get("sessions", [])) / 60),
                        "progress": round(min(1.0, (meta.get("furthest_frame", c["window"][0]) - c["window"][0]) / max(n - 1, 1)), 3),
                        "scanned": round(min(1.0, (sc - c["window"][0]) / max(n - 1, 1)), 3),
                        "scanned_s": round(min(n, sc - c["window"][0]) / 59.94, 1),
                        "eval_until_s": c.get("eval_until_s"), "search_new": c["search_new"],
                        "active_s": round(sum(s.get("active_s", 0) for s in meta.get("sessions", []))),
                        "file": str(csv_path.relative_to(self.out.parent)) if csv_path.is_relative_to(self.out.parent) else str(csv_path)})
        return out

    def get(self, cid):
        import cv2
        with self.lock:
            if cid not in self.clips:
                raise StayError(f"unknown clip {cid!r}")
            c = self.clips[cid]
            ok, why = self.available(c)
            if not ok:
                raise PermissionError(f"{cid} {why}")
            if cid not in self.logs:
                roi = self.roi[c["rec"]]
                ys = [p[1] for p in roi]
                crop = [max(min(ys) - 180, 0), min(max(ys) + 180, 1920)]
                clip = Clip(c["rec"], c["seqs"], crop)
                meta = {"clip": c["name"], "clip_id": cid, "role": c["role"], "rec": c["rec"], "seqs": c["seqs"],
                        "light": c["light"], "pass": c["pass"], "window_frames": c["window"], "eval_end_frame": c["eval_end"], "fps": clip.fps,
                        "frames_per_seq": SEQ_FRAMES, "registry": c["registry"], "protocol": PROTOCOL,
                        "roi": "config/roi.json v1", "tool": "scripts/30_stay_clicker.py", "git_commit": git_commit(),
                        "opencv": cv2.__version__, "coordinates": "full-resolution pixels of the portrait frame (as roi.json)",
                        "duration": "(end_frame - start_frame + 1) / fps; frames are clip frames (0 = first frame of the first seq)",
                        "waypoints": "frame:x:y clicks while following the bee (orientation only, not a full track)",
                        "model_output_shown": False}
                csv_path, meta_path = self.paths(c)
                log = StayLog(csv_path, meta_path, meta, clip, roi, c["window"])
                self.locks.append(take_lock(csv_path))
                log.save_meta()
                self.logs[cid] = log
            if self.active != cid:  # keep memory small: only the clip in use keeps decoded frames
                for other, lg in self.logs.items():
                    if other != cid:
                        lg.clip.drop_cache()
                self.active = cid
                lg = self.logs[cid]
                lg.clip.preload(lg.first, lg.last)
            return self.logs[cid]

    def close(self):
        for lg in self.logs.values():
            lg.save_meta()
        for p in self.locks:
            p.unlink(missing_ok=True)


def take_lock(csv_path):
    """One clicker per CSV: two servers writing the same file would lose stays."""
    path = csv_path.with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            pid = int(path.read_text().strip())
            if pid != os.getpid():
                os.kill(pid, 0)
                raise SystemExit(f"{csv_path.name} is open in another stay clicker (process {pid}); stop that one first")
        except (ValueError, ProcessLookupError):
            pass  # stale lock from a crashed run
    path.write_text(str(os.getpid()))
    return path


# ---------------------------------------------------------------- server
def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet terminal
            pass

        def send(self, code, body, ctype="application/json", cache=False):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def route(self):
            u = urlparse(self.path)
            return u.path, parse_qs(u.query).get("clip", [None])[0]

        def do_GET(self):
            path, cid = self.route()
            try:
                if path == "/":
                    return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if path == "/api/clips":
                    return self.send(200, {"tool": "stay_clicker", "clips": store.summary()})
                if path == "/api/state":
                    log = store.get(cid)
                    c = store.clips[cid]
                    return self.send(200, {
                        "id": cid, "clip": log.meta["clip"], "role": c["role"], "light": c["light"], "pass": c["pass"],
                        "fps": log.clip.fps, "first": log.first, "last": log.eval_end, "window_last": log.last, "crop": log.clip.crop, "width": 1080,
                        "roi": log.roi.tolist(), "seqs": log.clip.seqs, "rec": log.clip.rec, "done": log.meta["done"],
                        "scanned_frame": log.meta["scanned_frame"], "col_x": COL_X,
                        "scanned_cols": cols_of(log.meta, log.first) if log.meta.get("scanned_cols") else None,
                        "eval_end": c["eval_end"], "search_new": c["search_new"],
                        "active_s": round(sum(x.get("active_s", 0) for x in log.meta["sessions"])),
                        "start_types": list(START_TYPES), "end_types": list(END_TYPES),
                        "stays": sorted(log.stays.values(), key=lambda s: s["stay_id"]),
                        "csv": str(log.csv_path.relative_to(ROOT)) if log.csv_path.is_relative_to(ROOT) else str(log.csv_path)})
                if path == "/api/log":
                    return self.send(200, store.get(cid).recent())
                if path == "/api/check":
                    return self.send(200, store.get(cid).checks())
                if path == "/api/preload":
                    clip = store.get(cid).clip
                    return self.send(200, {"done": clip.preloaded, "total": clip.preload_total})
                if path.startswith("/frame/"):
                    _, _, fid, g = path.split("/")
                    log = store.get(fid)
                    g = int(g)
                    if not log.first <= g <= log.last:
                        return self.send(404, {"error": "frame outside the window"})
                    return self.send(200, log.clip.jpeg(g), "image/jpeg", cache=True)
                self.send(404, {"error": "not found"})
            except PermissionError as e:
                self.send(403, {"error": str(e)})
            except (StayError, ValueError, FileNotFoundError) as e:
                self.send(400, {"error": str(e)})

        def do_POST(self):
            path, cid = self.route()
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                log = store.get(cid)
                if path == "/api/stay":
                    return self.send(200, log.put(body))
                if path == "/api/delete":
                    log.delete(body["stay_id"])
                    return self.send(200, {"ok": True})
                if path == "/api/time":
                    log.heartbeat(body.get("seconds", 0), body.get("frame"), body.get("scanned"), body.get("scanned_cols"))
                    return self.send(200, {"ok": True})
                if path == "/api/done":
                    log.set_done(body.get("done", True))
                    return self.send(200, {"ok": True, "done": log.meta["done"]})
                self.send(404, {"error": "not found"})
            except PermissionError as e:
                self.send(403, {"error": str(e)})
            except (StayError, KeyError, ValueError) as e:
                self.send(400, {"error": str(e)})

    return Handler


# ---------------------------------------------------------------- setup
def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def bind(store, port, tries=20):
    """First free port from `port` on; another program on the port (e.g. a local MCP proxy) is simply skipped."""
    import errno
    import urllib.request
    for p in range(port, port + tries):
        try:
            return ThreadingHTTPServer(("127.0.0.1", p), make_handler(store))
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
            try:  # an older stay clicker? then point to it instead of starting a second one
                with urllib.request.urlopen(f"http://127.0.0.1:{p}/api/clips", timeout=1) as r:
                    if json.loads(r.read()).get("tool") == "stay_clicker":
                        sys.exit(f"the stay clicker already runs on http://127.0.0.1:{p}/ : use that tab, "
                                 "or stop it with Ctrl+C in its terminal")
            except (OSError, ValueError):
                pass
            print(f"port {p} is used by another program, trying {p + 1}")
    sys.exit(f"no free port in {port}-{port + tries - 1}; pass --port")


def serve(store, port, clip=None, open_browser=True):
    import signal
    srv = bind(store, port)
    url = f"http://127.0.0.1:{srv.server_address[1]}/" + (f"?clip={clip}" if clip else "")

    def on_term(*_):  # a plain `kill` stops as cleanly as Ctrl+C (locks removed, meta saved)
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    for c in store.summary():
        tag = {"test": "TEST", "train": "trn "}.get(c["role"], "val ")
        print(f"  {c['id']:9s} {tag} rec {c['rec']} seq {c['seqs'][0]:03d}-{c['seqs'][-1]:03d} {c['seconds']:5.1f} s "
              f"{c['light']:6s} {c['n_stays']:4d} stays{'  done' if c['done'] else ''}")
    print(f"open {url}   (Ctrl+C here to stop; every bee is saved the moment it is finished)")
    if open_browser:
        import webbrowser
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        store.close()
        print("\nstopped; stays per clip:", {c["id"]: c["n_stays"] for c in store.summary()})


# ---------------------------------------------------------------- self-test
def self_test(a):
    import cv2
    import random
    import shutil
    import tempfile
    import urllib.error
    import urllib.request
    tmp = Path(tempfile.mkdtemp(prefix="stayclick_"))
    try:
        reg, _ = load_registry(REGISTRY)
        clips = load_registries([REGISTRY, TRAIN_REGISTRY])
        assert list(clips)[:4] == ["V1", "T1", "T3", "V1b"] and list(clips)[4:] == [f"TR{i:02d}" for i in range(1, 13)]
        assert all(clips[k]["role"] == "train" and not clips[k]["search_new"] and clips[k]["window"] == [0, 598]
                   and clips[k]["registry"] == "config/train_tracks_v1.json" for k in list(clips)[4:])
        assert clips["V1b"]["window"] == [0, 598] and clips["V1"]["eval_end"] == 1797
        # registry guard: a val clip in a test block, or across a gap, is refused
        bad = dict(reg, clips=[dict(reg["clips"][0], seqs=[70, 71])])
        (tmp / "bad.json").write_text(json.dumps(bad))
        try:
            load_registry(tmp / "bad.json")
            raise AssertionError("val clip in a test block accepted")
        except SystemExit as e:
            assert "not inside one val block" in str(e)
        print(f"ok  registry: {len(clips)} clips inside their split blocks; val clip in a test block refused")
        store = Store(clips, tmp / "ground_truth")
        # 1) frame exactness on V1: random access (seek, forward decode, cache) == sequential decode
        clip = store.get("V1").clip
        rng = random.Random(0)
        want = sorted({0, 1799, 1800, 3599, 3600, clip.n - 1} | {rng.randrange(clip.n) for _ in range(20)})
        order = want[:]
        rng.shuffle(order)
        got = {g: clip.get(g).copy() for g in order}
        g0 = 0
        for p in clip.paths:
            cap = cv2.VideoCapture(str(p))
            for local in range(SEQ_FRAMES):
                ok, fr = cap.read()
                assert ok
                if g0 + local in got:
                    assert np.array_equal(got[g0 + local], fr[clip.crop[0]:clip.crop[1]]), f"frame {g0 + local} differs"
            g0 += SEQ_FRAMES
        print(f"ok  frame access exact on {len(want)} frames of V1 (both sequence boundaries), fps {clip.fps:.3f}")
        # 2) API through a real server on a free port
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"

        def call(path, body=None):
            req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req) as r:
                    raw = r.read()
                    ct = r.headers["Content-Type"]
                    return r.status, raw if ct.startswith("image") else raw.decode() if "html" in ct else json.loads(raw)
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())

        code, html = call("/")
        assert code == 200 and "<canvas" in html and "clip-list" in html
        code, lst = call("/api/clips")
        assert lst["tool"] == "stay_clicker" and [c["id"] for c in lst["clips"]] == list(clips)
        code, st = call("/api/state?clip=V1")
        assert code == 200 and st["last"] == 1797 and st["window_last"] == clip.n - 1 and st["stays"] == [] and st["role"] == "val"
        code, jpg = call("/frame/V1/3600")
        dec = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        assert dec.shape == clip.get(3600).shape and np.abs(dec.astype(int) - clip.get(3600)).mean() < 3
        assert call(f"/frame/V1/{clip.n}")[0] == 404 and call("/api/state?clip=X9")[0] == 400
        P = lambda f, x, y, t: {"frame": f, "x": x, "y": y, "type": t}
        code, s4 = call("/api/stay?clip=V1", {"start": P(1700, 600, 950, "landed"), "end": P(1797, 600, 950, "clip_end")})
        assert code == 200 and s4["end_censored"] == "yes"     # still there at the end of the scored 30 s (decision 79)
        assert call("/api/stay?clip=V1", {"start": P(1700, 600, 950, "landed"), "end": P(1750, 600, 950, "clip_end")})[0] == 400
        assert call("/api/delete?clip=V1", {"stay_id": s4["stay_id"]})[0] == 200
        code, s1 = call("/api/stay?clip=V1", {"start": P(0, 500, 900, "clip_start"), "end": P(119, 520, 905, "into_crowd"),
                                              "waypoints": [[60, 510, 902], [500, 1, 1]], "flags": ["unsure", "bogus"]})
        assert code == 200 and s1["stay_id"] == 1 and s1["end_censored"] == "yes" and s1["start_censored"] == "clip_start"
        assert s1["duration_s"] == f"{120 / clip.fps:.3f}" and s1["waypoints"] == [[60, 510, 902]] and s1["flags"] == ["unsure"]
        code, s2 = call("/api/stay?clip=V1", {"start": P(3595, 300, 950, "landed"), "end": P(3610, 310, 940, "flew_off"),
                                              "flags": ["wasp"]})
        assert (s2["start_seq"], s2["start_seq_frame"], s2["end_seq"], s2["end_seq_frame"]) == (64, 1795, 65, 10)
        for body, msg in [({"start": P(5, 1, 900, "clip_start"), "end": P(9, 1, 900, "flew_off")}, "clip_start"),
                          ({"start": P(0, 1, 900, "landed"), "end": P(9, 1, 900, "flew_off")}, "clip_start"),
                          ({"start": P(9, 1, 900, "landed"), "end": P(5, 1, 900, "flew_off")}, "before the start"),
                          ({"start": P(9, 1, 900, "landed"), "end": P(20, 1, 900, "clip_end")}, "clip_end"),
                          ({"start": P(9, 1, 900, "landed"), "end": P(20, 1, 900, "teleported")}, "unknown"),
                          ({"start": P(9, 1, 900, "landed"), "end": {"frame": 20}}, "needs frame")]:
            code, r = call("/api/stay?clip=V1", body)
            assert code == 400 and msg in r["error"], (body, r)
        code, s2b = call("/api/stay?clip=V1", {"stay_id": 2, "start": P(3595, 300, 950, "landed"),
                                               "end": P(3630, 330, 600, "entered_hive"), "flags": ["wasp", "unsure"]})
        assert s2b["end_frame"] == 3630 and s2b["end_in_roi"] == 0 and s2b["start_in_roi"] == 1
        assert call("/api/delete?clip=V1", {"stay_id": 2})[0] == 200 and call("/api/delete?clip=V1", {"stay_id": 2})[0] == 400
        assert call("/api/time?clip=V1", {"seconds": 30, "frame": 2700})[0] == 200
        # open stay: marked now, followed later; "done" is refused while one is open; finishing keeps the id
        code, o = call("/api/stay?clip=V1", {"start": P(0, 700, 950, "clip_start"), "waypoints": [[300, 710, 951]]})
        assert code == 200 and o["status"] == "open" and o["end_frame"] is None and o["waypoints"] == [[300, 710, 951]]
        code, r = call("/api/done?clip=V1", {"done": True})
        assert code == 400 and "not followed" in r["error"]
        code, ck = call("/api/check?clip=V1")
        assert ck["blocking"] and ck["n_open"] == 1, ck
        code, d = call("/api/stay?clip=V1", {"start": P(300, 712, 953, "landed"), "end": P(320, 712, 953, "flew_off"), "flags": ["unsure"]})
        code, ck = call("/api/check?clip=V1")
        assert any("double mark" in w and f"#{o['stay_id']}/#{d['stay_id']}" in w for w in ck["warnings"]), ck
        assert any("unsure" in w for w in ck["warnings"]) and any("searched only up to" in w for w in ck["warnings"]), ck
        assert call("/api/delete?clip=V1", {"stay_id": d["stay_id"]})[0] == 200
        code, lg = call("/api/log?clip=V1")
        acts = [e["action"] for e in lg]
        assert acts == ["mark", "delete", "mark", "mark", "fix_end", "delete", "mark", "mark", "delete"], acts
        code, o2 = call("/api/stay?clip=V1", {"stay_id": o["stay_id"], "start": P(0, 700, 950, "clip_start"),
                                              "waypoints": [[300, 710, 951]], "end": P(600, 720, 952, "entered_hive")})
        assert o2["status"] == "done" and o2["stay_id"] == o["stay_id"] and o2["duration_s"] == f"{601 / clip.fps:.3f}"
        assert call("/api/log?clip=V1")[1][-1]["action"] == "end"
        assert call("/api/delete?clip=V1", {"stay_id": o["stay_id"]})[0] == 200
        # preload: the background reader fills the JPEG cache in order, with the exact frames
        import time as _t
        _t.sleep(3)
        code, pl = call("/api/preload?clip=V1")
        assert pl["total"] == clip.n and pl["done"] > 50, pl
        k = pl["done"] - 1
        with clip.lock:
            data = clip.jpg[k]
        assert np.abs(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).astype(int) - clip.get(k)).mean() < 3
        # blind pass: locked until V1 is done, then its own file, window = seq 064 only
        code, r = call("/api/state?clip=V1b")
        assert code == 403 and "after V1" in r["error"]
        assert call("/api/done?clip=V1", {"done": True})[1]["done"] is True
        code, sb = call("/api/state?clip=V1b")
        assert code == 200 and (sb["first"], sb["last"], sb["stays"], sb["pass"]) == (0, 598, [], 2)
        code, r = call("/api/stay?clip=V1b", {"start": P(700, 500, 900, "landed"), "end": P(750, 1, 900, "flew_off")})
        assert code == 400 and "outside the window" in r["error"]
        code, sb1 = call("/api/stay?clip=V1b", {"start": P(0, 500, 900, "clip_start"), "end": P(100, 1, 900, "flew_off")})
        assert code == 200 and sb1["start_censored"] == "clip_start"
        # test clip: own folder
        code, t = call("/api/stay?clip=T3", {"start": P(10, 500, 900, "landed"), "end": P(30, 500, 900, "flew_off")})
        assert code == 200 and (tmp / "ground_truth/test/stays_T3_rec2125_seq007-008.csv").exists()
        assert not (tmp / "ground_truth/stays_T3_rec2125_seq007-008.csv").exists()
        summ = {c["id"]: c for c in call("/api/clips")[1]["clips"]}
        assert summ["V1"]["done"] and summ["V1"]["n_stays"] == 1 and summ["V1"]["progress"] == 1.0
        assert summ["V1"]["scanned"] == 0 and summ["V1"]["active_s"] == 30   # jumps are not "searched"
        assert summ["V1b"]["n_stays"] == 1 and summ["T3"]["n_stays"] == 1
        srv.shutdown()
        store.close()
        assert not list((tmp / "ground_truth").rglob("*.lock"))
        # 3) round trip: reload from disk
        store2 = Store(clips, tmp / "ground_truth")
        lg = store2.get("V1")
        assert sorted(lg.stays) == [1] and lg.stays[1]["waypoints"] == [[60, 510, 902]] and lg.meta["done"]
        rows = list(csv.DictReader(open(lg.csv_path)))
        assert list(rows[0].keys()) == COLUMNS and rows[0]["waypoints"] == "60:510:902"
        meta = json.loads(lg.meta_path.read_text())
        assert meta["model_output_shown"] is False and meta["sessions"][0]["active_s"] == 30
        assert sorted(p.name for p in (tmp / "ground_truth").glob("stays_*.csv")) == [
            "stays_V1_rec2123_seq063-065.csv", "stays_V1b_rec2123_seq063-065_pass2.csv"]
        store2.close()
        print("ok  API: start page, clip list, frames, stays checked by protocol v1 (6 invalid refused), sequence "
              "boundary, flags, waypoints, edit, delete, open stays (done refused while open), action log, quality checks (double marks, "
              "unsure, not played to the end), background preload, "
              "clicking time + progress, done flag, blind pass locked until V1 "
              "is done and limited to seq 064 in its own file, test clips in test/, reload, locks released")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    a = parse_args()
    if a.self_test:
        return self_test(a)
    clips = load_registries(a.registry)
    if a.clip and a.clip not in clips:
        sys.exit(f"unknown clip {a.clip!r}; clips: {', '.join(clips)}")
    serve(Store(clips, a.out), a.port, a.clip, not a.no_browser)


if __name__ == "__main__":
    main()
