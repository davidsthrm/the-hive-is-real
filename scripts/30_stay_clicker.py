"""Phase 4: click the stay ground truth of one GT clip, one bee at a time (local web app in your browser).

Run:  .venv/bin/python scripts/30_stay_clicker.py                                   val clip 2123 seq 064-065 (default)
      .venv/bin/python scripts/30_stay_clicker.py --pass 2 --end-s 30                blind second pass, first 30 s
      .venv/bin/python scripts/30_stay_clicker.py --rec 2123 --seqs 70 71 --test-clip   test clip (only after the freeze)
      .venv/bin/python scripts/30_stay_clicker.py --self-test                         frame exactness + API checks, no browser
      Opens the page in the browser on the first free port from 8765 (other local programs, e.g. an MCP proxy, are
      skipped; the terminal prints the URL); stop with Ctrl+C (everything is saved already). One clicker per CSV:
      a second start on the same clip and pass is refused (lock file next to the CSV, removed on stop).
How to click: docs/stay_protocol_v1.md (the sidebar also says what to do next).
Input:  data/raw/videos/rec<REC>_seq<IDX>.mp4 (consecutive sequences of ONE recording, played as one timeline),
        config/roi.json (ROI v1, drawn for orientation), scripts/30_stay_clicker.html (the page).
Output: data/ground_truth/stays_<clip>[_pass<N>].csv   one row per stay: start/end frame, point, type, censoring, flags,
                                                        waypoints (the clicks while following the bee)
        data/ground_truth/stays_<clip>[_pass<N>].meta.json   clip, window, protocol, versions, clicking time per session.
        Track ground truth never leaves the Mac (git-ignored data/; the server listens on 127.0.0.1 only).

Why this way:
- A local server decodes every frame with the pinned OpenCV (decision 53) and sends it to the page by frame index, so the
  frame numbers in the CSV are the frames the tracker sees. A page that played the MP4 itself (e.g. GitHub Pages) would
  use the browser's decoder, and HTML5 video cannot step to an exact frame. --self-test checks the frames against a
  sequential decode.
- Frames only, no model output (lecture S.46: the GT must not inherit the tracker's errors).
- One bee at a time: you click a bee, the page spotlights it while you follow it, you mark where it leaves the board, and
  the page returns to the frame you came from. Clicks while following become waypoints, so every logged bee carries a
  numbered dot that moves with it: any bee without a dot still has to be logged.
- Points are full-resolution pixels of the portrait frame (the coordinates of roi.json and of the tracks).
- Duration = (end_frame - start_frame + 1) / fps: start and end are the first and last frame on the board.
- The server, not the page, checks every stay and derives censoring and duration, so the CSV follows protocol v1 even
  if the page has a bug: clip_start only at the first frame of the window, clip_end only at the last.
- Pass 2 loads only its own file, so the second annotation is blind to the first (human ceiling, S.206-212).
"""
import argparse
import csv
import datetime as dt
import json
import os
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / "data/raw/videos"
OUT_DIR = ROOT / "data/ground_truth"
PAGE = Path(__file__).with_suffix(".html")
PROTOCOL = "docs/stay_protocol_v1.md"
SEQ_FRAMES = 1800

START_TYPES = {"landed": "no", "from_hive": "no", "climbed_on_front": "no", "image_border": "image_border",
               "from_crowd": "crowd", "clip_start": "clip_start"}          # type -> start_censored
END_TYPES = {"flew_off": "no", "walked_off_front": "no", "entered_hive": "no", "image_border": "yes",
             "into_crowd": "yes", "lost": "yes", "clip_end": "yes"}          # type -> end_censored
FLAGS = ("wasp", "unsure")
COLUMNS = ["stay_id", "start_frame", "start_seq", "start_seq_frame", "start_t_s", "start_x", "start_y", "start_type",
           "start_censored", "end_frame", "end_seq", "end_seq_frame", "end_t_s", "end_x", "end_y", "end_type",
           "end_censored", "duration_s", "flags", "start_in_roi", "end_in_roi", "waypoints"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rec", type=int, default=2123, help="recording (default 2123)")
    ap.add_argument("--seqs", type=int, nargs="+", default=[64, 65], help="consecutive sequence indices (default 64 65)")
    ap.add_argument("--pass", dest="pass_no", type=int, default=1, help="annotation pass; 2 = blind re-click (default 1)")
    ap.add_argument("--start-s", type=float, help="window start in seconds of the clip (default: clip start)")
    ap.add_argument("--end-s", type=float, help="window end in seconds of the clip (default: clip end)")
    ap.add_argument("--test-clip", action="store_true", help="required for test sequences (only after the freeze)")
    ap.add_argument("--crop", type=int, nargs=2, default=None, metavar=("Y0", "Y1"),
                    help="rows of the portrait frame to show (default: ROI +- 180 px)")
    ap.add_argument("--port", type=int, default=8765, help="local port (default 8765)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="output folder (default data/ground_truth)")
    ap.add_argument("--self-test", action="store_true", help="check frame access and the API, no browser")
    return ap.parse_args(argv)


# ---------------------------------------------------------------- frames
class Clip:
    """Consecutive sequences of one recording as one frame-exact timeline; returns the cropped board strip (BGR)."""

    def __init__(self, rec, seqs, crop, cache_frames=600):
        import cv2
        self.cv2 = cv2
        if list(seqs) != list(range(seqs[0], seqs[0] + len(seqs))):
            sys.exit(f"sequences must be consecutive and ascending (one recording, never concatenated across): {seqs}")
        self.rec, self.seqs, self.crop = rec, list(seqs), crop
        self.paths = [VIDEOS / f"rec{rec}_seq{s:03d}.mp4" for s in self.seqs]
        self.caps, self.pos = [], []
        for p in self.paths:
            if not p.exists():
                sys.exit(f"missing video {p.relative_to(ROOT)} (scripts/02_download_sequences.py)")
            cap = cv2.VideoCapture(str(p))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if n != SEQ_FRAMES:
                sys.exit(f"{p.name}: {n} frames, expected {SEQ_FRAMES}")
            self.caps.append(cap)
            self.pos.append(0)
        self.fps = self.caps[0].get(cv2.CAP_PROP_FPS)
        self.n = SEQ_FRAMES * len(self.seqs)
        self.cache, self.jpg = OrderedDict(), OrderedDict()
        self.cache_frames = cache_frames
        self.lock = threading.Lock()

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
        if g in self.jpg:
            return self.jpg[g]
        ok, buf = self.cv2.imencode(".jpg", self.get(g), [self.cv2.IMWRITE_JPEG_QUALITY, 92])
        data = buf.tobytes()
        with self.lock:
            self.jpg[g] = data
            if len(self.jpg) > 2 * self.cache_frames:
                self.jpg.popitem(last=False)
        return data


# ---------------------------------------------------------------- stay log
class StayError(ValueError):
    pass


class StayLog:
    """The stays of one clip and pass; checked by protocol v1 and saved atomically after every change."""

    def __init__(self, csv_path, meta_path, meta, clip, roi, window):
        self.csv_path, self.meta_path, self.meta = csv_path, meta_path, meta
        self.clip, self.roi = clip, np.array(roi, dtype=np.float32)
        self.first, self.last = window
        self.stays = {}
        self.lock = threading.Lock()
        if csv_path.exists():
            with open(csv_path, newline="") as f:
                for r in csv.DictReader(f):
                    s = self._from_row(r)
                    self.stays[s["stay_id"]] = s
        if meta_path.exists():
            old = json.loads(meta_path.read_text())
            for k in ("rec", "seqs", "pass", "window_frames"):
                if old.get(k) != meta.get(k):
                    sys.exit(f"{meta_path.name}: {k} = {old.get(k)} differs from this call ({meta.get(k)}); "
                             "use the same arguments as before or another --pass")
            self.meta["sessions"] = old.get("sessions", [])
        else:
            self.meta["sessions"] = []
        self.meta["sessions"].append({"start_utc": now(), "active_s": 0, "n_stays_after": len(self.stays)})

    @staticmethod
    def _from_row(r):
        s = dict(r)
        for k in ("stay_id", "start_frame", "start_seq", "start_seq_frame", "start_x", "start_y", "end_frame", "end_seq",
                  "end_seq_frame", "end_x", "end_y", "start_in_roi", "end_in_roi"):
            s[k] = int(r[k])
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
        """Check one stay from the page against protocol v1; returns the CSV row (dict)."""
        st = self._point("start", payload.get("start") or {}, START_TYPES)
        en = self._point("end", payload.get("end") or {}, END_TYPES)
        if en["end_frame"] < st["start_frame"]:
            raise StayError("end frame is before the start frame")
        if (st["start_type"] == "clip_start") != (st["start_frame"] == self.first):
            raise StayError("clip_start is the type of, and only of, a stay starting at the first frame of the window")
        if (en["end_type"] == "clip_end") != (en["end_frame"] == self.last):
            raise StayError("clip_end is the type of, and only of, a stay ending at the last frame of the window")
        flags = [f for f in FLAGS if f in (payload.get("flags") or [])]
        wps = sorted({int(w[0]): [int(w[0]), int(round(w[1])), int(round(w[2]))] for w in payload.get("waypoints") or []
                      if st["start_frame"] < int(w[0]) < en["end_frame"]}.values())
        return {**st, **en, "start_censored": START_TYPES[st["start_type"]], "end_censored": END_TYPES[en["end_type"]],
                "duration_s": f"{(en['end_frame'] - st['start_frame'] + 1) / self.clip.fps:.3f}", "flags": flags,
                "waypoints": wps}

    def put(self, payload):
        row = self.make(payload)
        with self.lock:
            sid = payload.get("stay_id")
            if sid is None:
                sid = max(self.stays, default=0) + 1
            elif int(sid) not in self.stays:
                raise StayError(f"stay {sid} does not exist")
            row["stay_id"] = int(sid)
            self.stays[row["stay_id"]] = row
            self.save()
        return row

    def delete(self, sid):
        with self.lock:
            if self.stays.pop(int(sid), None) is None:
                raise StayError(f"stay {sid} does not exist")
            self.save()

    def add_time(self, seconds):
        with self.lock:
            self.meta["sessions"][-1]["active_s"] += max(0, min(float(seconds), 120.0))
            self.save_meta()

    def save(self):
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.csv_path.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            for s in sorted(self.stays.values(), key=lambda s: (s["start_frame"], s["stay_id"])):
                w.writerow({**{k: s[k] for k in COLUMNS}, "flags": ";".join(s["flags"]),
                            "waypoints": ";".join(":".join(map(str, p)) for p in s["waypoints"])})
        os.replace(tmp, self.csv_path)
        self.save_meta()

    def save_meta(self):
        self.meta["n_stays"] = len(self.stays)
        self.meta["updated_utc"] = now()
        self.meta["sessions"][-1]["n_stays_after"] = len(self.stays)
        self.meta["sessions"][-1]["active_s"] = round(self.meta["sessions"][-1]["active_s"])
        tmp = self.meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.meta, indent=1))
        os.replace(tmp, self.meta_path)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- server
def make_handler(log):
    clip = log.clip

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

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/state":
                return self.send(200, {
                    "clip": log.meta["clip"], "pass": log.meta["pass"], "fps": clip.fps, "first": log.first,
                    "last": log.last, "crop": clip.crop, "width": 1080, "roi": log.roi.tolist(),
                    "seqs": clip.seqs, "rec": clip.rec, "start_types": list(START_TYPES), "end_types": list(END_TYPES),
                    "stays": sorted(log.stays.values(), key=lambda s: s["stay_id"]), "csv": str(log.csv_path.relative_to(ROOT))
                    if log.csv_path.is_relative_to(ROOT) else str(log.csv_path)})
            if path.startswith("/frame/"):
                try:
                    g = int(path.rsplit("/", 1)[1])
                except ValueError:
                    return self.send(400, {"error": "bad frame"})
                if not log.first <= g <= log.last:
                    return self.send(404, {"error": "frame outside the window"})
                return self.send(200, clip.jpeg(g), "image/jpeg", cache=True)
            self.send(404, {"error": "not found"})

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/api/stay":
                    return self.send(200, log.put(body))
                if self.path == "/api/delete":
                    log.delete(body["stay_id"])
                    return self.send(200, {"ok": True})
                if self.path == "/api/time":
                    log.add_time(body.get("seconds", 0))
                    return self.send(200, {"ok": True})
                self.send(404, {"error": "not found"})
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


def build(a):
    import cv2
    roi = json.loads((ROOT / "config/roi.json").read_text())["recordings"][str(a.rec)]["polygon"]
    split = json.loads((ROOT / "splits/split_v1.json").read_text())
    if (a.rec == 2125 or any(s in split["blocks_rec2123"]["test"] for s in a.seqs)) and not a.test_clip:
        sys.exit("these are test sequences: click them only after the freeze (STATUS), then add --test-clip")
    ys = [p[1] for p in roi]
    crop = a.crop or [max(min(ys) - 180, 0), min(max(ys) + 180, 1920)]
    clip = Clip(a.rec, a.seqs, crop)
    first = 0 if a.start_s is None else int(round(a.start_s * clip.fps))
    last = clip.n - 1 if a.end_s is None else int(round(a.end_s * clip.fps)) - 1
    if not 0 <= first < last < clip.n:
        sys.exit(f"window {first}-{last} outside the clip (0-{clip.n - 1})")
    name = f"rec{a.rec}_seq{a.seqs[0]:03d}" + (f"-{a.seqs[-1]:03d}" if len(a.seqs) > 1 else "")
    suffix = "" if a.pass_no == 1 else f"_pass{a.pass_no}"
    if a.pass_no == 1 and (a.start_s is not None or a.end_s is not None):
        suffix = f"_f{first}-{last}"
    meta = {"clip": name, "rec": a.rec, "seqs": a.seqs, "pass": a.pass_no, "window_frames": [first, last],
            "fps": clip.fps, "frames_per_seq": SEQ_FRAMES, "protocol": PROTOCOL, "roi": "config/roi.json v1",
            "tool": "scripts/30_stay_clicker.py", "git_commit": git_commit(), "opencv": cv2.__version__,
            "coordinates": "full-resolution pixels of the portrait frame (as roi.json)",
            "duration": "(end_frame - start_frame + 1) / fps; frames are clip frames (0 = first frame of the first seq)",
            "waypoints": "frame:x:y clicks while following the bee (orientation only, not a full track)",
            "model_output_shown": False}
    return StayLog(a.out / f"stays_{name}{suffix}.csv", a.out / f"stays_{name}{suffix}.meta.json", meta, clip, roi,
                   (first, last))


def bind(log, port, tries=20):
    """First free port from `port` on; another program on the port (e.g. a local MCP proxy) is simply skipped."""
    import errno
    import urllib.request
    for p in range(port, port + tries):
        try:
            return ThreadingHTTPServer(("127.0.0.1", p), make_handler(log))
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
            try:  # is it an older stay clicker? then say so instead of starting a second one
                with urllib.request.urlopen(f"http://127.0.0.1:{p}/api/state", timeout=1) as r:
                    other = json.loads(r.read())
                if other.get("clip") == log.meta["clip"] and other.get("pass") == log.meta["pass"]:
                    sys.exit(f"this clip already runs on http://127.0.0.1:{p}/ ({other['clip']} pass {other['pass']}): "
                             "use that tab, or stop it with Ctrl+C in its terminal")
            except (OSError, ValueError):
                pass
            print(f"port {p} is used by another program, trying {p + 1}")
    sys.exit(f"no free port in {port}-{port + tries - 1}; pass --port")


def lock(log):
    """One clicker per CSV: two servers writing the same file would lose stays."""
    path = log.csv_path.with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            pid = int(path.read_text().strip())
            os.kill(pid, 0)
            sys.exit(f"{log.csv_path.name} is open in another stay clicker (process {pid}); stop that one first")
        except (ValueError, ProcessLookupError):
            pass  # stale lock from a crashed run
        except PermissionError:
            sys.exit(f"{log.csv_path.name} is locked by process {path.read_text().strip()}")
    path.write_text(str(os.getpid()))
    return path


def serve(log, port, open_browser=True):
    srv = bind(log, port)  # may exit before anything is locked
    try:
        lock_path = lock(log)
    except SystemExit:
        srv.server_close()
        raise
    port = srv.server_address[1]
    url = f"http://127.0.0.1:{port}/"
    print(f"{log.meta['clip']} pass {log.meta['pass']}: frames {log.first}-{log.last} "
          f"({(log.last - log.first + 1) / log.clip.fps:.1f} s), {len(log.stays)} stays loaded from {log.csv_path.name}")
    print(f"open {url}   (Ctrl+C here to stop; every change is saved immediately)")
    import signal

    def on_term(*_):  # a plain `kill` stops as cleanly as Ctrl+C (lock removed, meta saved)
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    if open_browser:
        import webbrowser
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        log.save_meta()
        lock_path.unlink(missing_ok=True)
        print(f"\n{len(log.stays)} stays in {log.csv_path}")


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
        a.out, a.pass_no, a.start_s, a.end_s = tmp, 1, None, None
        log = build(a)
        clip = log.clip
        # 1) frame exactness: random access (seek, forward decode, cache) == sequential decode
        rng = random.Random(0)
        want = sorted({0, 1, 899, 1799, 1800, 1801, clip.n - 1} | {rng.randrange(clip.n) for _ in range(20)})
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
        print(f"ok  frame access exact on {len(want)} frames (incl. seq boundary 1799/1800), fps {clip.fps:.3f}")
        # 2) API through a real server on a free port
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(log))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"

        def call(path, body=None):
            req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req) as r:
                    raw = r.read()
                    return r.status, (raw if r.headers["Content-Type"].startswith("image") else
                                      raw.decode() if "html" in r.headers["Content-Type"] else json.loads(raw))
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())

        code, html = call("/")
        assert code == 200 and "<canvas" in html
        code, st = call("/api/state")
        assert code == 200 and st["last"] == clip.n - 1 and st["stays"] == []
        code, jpg = call("/frame/1800")
        dec = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        assert dec.shape == clip.get(1800).shape and np.abs(dec.astype(int) - clip.get(1800)).mean() < 3
        assert call(f"/frame/{clip.n}")[0] == 404
        P = lambda f, x, y, t: {"frame": f, "x": x, "y": y, "type": t}
        code, s1 = call("/api/stay", {"start": P(0, 500, 900, "clip_start"), "end": P(119, 520, 905, "into_crowd"),
                                      "waypoints": [[60, 510, 902], [500, 1, 1]], "flags": ["unsure", "bogus"]})
        assert code == 200 and s1["stay_id"] == 1 and s1["end_censored"] == "yes" and s1["start_censored"] == "clip_start"
        assert s1["duration_s"] == f"{120 / clip.fps:.3f}" and s1["waypoints"] == [[60, 510, 902]] and s1["flags"] == ["unsure"]
        code, s2 = call("/api/stay", {"start": P(1795, 300, 950, "landed"), "end": P(1810, 310, 940, "flew_off"),
                                      "flags": ["wasp"]})
        assert (s2["start_seq"], s2["start_seq_frame"], s2["end_seq"], s2["end_seq_frame"]) == (a.seqs[0], 1795, a.seqs[1], 10)
        assert s2["start_censored"] == "no" and s2["end_censored"] == "no"
        code, s3 = call("/api/stay", {"start": P(3000, 700, 1000, "from_crowd"), "end": P(clip.n - 1, 700, 1000, "clip_end")})
        assert s3["start_censored"] == "crowd" and s3["end_censored"] == "yes"
        bad = [({"start": P(5, 1, 900, "clip_start"), "end": P(9, 1, 900, "flew_off")}, "clip_start"),
               ({"start": P(0, 1, 900, "landed"), "end": P(9, 1, 900, "flew_off")}, "clip_start"),
               ({"start": P(9, 1, 900, "landed"), "end": P(5, 1, 900, "flew_off")}, "before the start"),
               ({"start": P(9, 1, 900, "landed"), "end": P(20, 1, 900, "clip_end")}, "clip_end"),
               ({"start": P(9, 1, 900, "landed"), "end": P(20, 1, 900, "teleported")}, "unknown"),
               ({"start": P(9, 1, 900, "landed")}, "needs frame")]
        for body, msg in bad:
            code, r = call("/api/stay", body)
            assert code == 400 and msg in r["error"], (body, r)
        code, s2b = call("/api/stay", {"stay_id": 2, "start": P(1795, 300, 950, "landed"),
                                       "end": P(1830, 330, 600, "entered_hive"), "flags": ["wasp", "unsure"]})
        assert s2b["end_frame"] == 1830 and s2b["end_in_roi"] == 0 and s2b["start_in_roi"] == 1
        assert call("/api/delete", {"stay_id": 3})[0] == 200 and call("/api/delete", {"stay_id": 3})[0] == 400
        assert call("/api/time", {"seconds": 30})[0] == 200
        srv.shutdown()
        # 3) round trip: reload from disk
        log2 = build(a)
        assert sorted(log2.stays) == [1, 2] and log2.stays[2]["flags"] == ["wasp", "unsure"]
        assert log2.stays[1]["waypoints"] == [[60, 510, 902]]
        rows = list(csv.DictReader(open(log2.csv_path)))
        assert list(rows[0].keys()) == COLUMNS and rows[0]["waypoints"] == "60:510:902"
        meta = json.loads(log2.meta_path.read_text())
        assert meta["model_output_shown"] is False and meta["n_stays"] == 2 and meta["sessions"][0]["active_s"] == 30
        # 4) guards
        for argv in (["--seqs", "70", "71"], ["--rec", "2125", "--seqs", "7", "8"]):
            try:
                build(parse_args(argv + ["--out", str(tmp)]))
                raise AssertionError("test clip opened without --test-clip")
            except SystemExit as e:
                assert "test sequences" in str(e)
        print("ok  API: page, state, frames (JPEG close to the decoded frame), stays checked by protocol v1 "
              "(6 invalid stays refused), seq boundary, flags, waypoints, edit, delete, clicking time, reload, test-clip guard")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    a = parse_args()
    if a.self_test:
        return self_test(a)
    serve(build(a), a.port, not a.no_browser)


if __name__ == "__main__":
    main()
