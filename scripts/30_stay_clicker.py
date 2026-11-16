"""Phase 4: click the stay ground truth of one GT clip (start and end of every bee's stay on the landing board).

Run:  .venv/bin/python scripts/30_stay_clicker.py                                   val clip 2123 seq 064-065 (default)
      .venv/bin/python scripts/30_stay_clicker.py --pass 2 --start-s 30 --end-s 60   blind second pass of 30 s
      .venv/bin/python scripts/30_stay_clicker.py --rec 2123 --seqs 70 71 --test-clip   test clip (only after the freeze)
      .venv/bin/python scripts/30_stay_clicker.py --self-test                         frame-exactness + scripted session, no window
Keys:  press h in the window (full list and protocol: docs/stay_protocol_v1.md).
Input:  data/raw/videos/rec<REC>_seq<IDX>.mp4 (consecutive sequences of ONE recording, played as one timeline),
        config/roi.json (ROI v1, drawn for orientation only).
Output: data/ground_truth/stays_<clip>[_pass<N>].csv   one row per stay (frame, point, start/end type, flags),
        data/ground_truth/stays_<clip>[_pass<N>].meta.json   clip, window, protocol, versions, labelling time per session.
        Track ground truth never leaves the Mac (git-ignored data/, AGENTS.md). The CSV is saved after every change and
        loaded again on the next start, so a session can be stopped and resumed at any time.

Why this way:
- Frames only, no model output (lecture S.46: never a model as judge; the GT must not inherit the tracker's errors).
- Frames come from the pinned OpenCV decoder (decision 53), the same pixels the tracker will see; frame index = position
  in the decoded video, checked against a sequential decode by --self-test (seeking in H.264 can land off by frames).
- Points are stored in full-resolution pixels of the portrait frame, the coordinates of roi.json and of the tracks, so the
  Level-3 scorer can gate on distance without conversion.
- Duration = (end_frame - start_frame + 1) / fps: start and end are the first and last frame the bee is on the board
  (centroid inside the ROI polygon, annotation policy), so a one-frame stay lasts 1/fps.
- Start/end types carry the censoring (protocol v1): a stay starting at the first frame of the window is `clip_start`,
  one ending at the last frame is `clip_end`, both set automatically; crowd, image border and "lost" are censored too.
- Pass 2 loads only its own file, so the second annotation is blind to the first (human ceiling, S.206-212).
"""
import argparse
import csv
import datetime as dt
import json
import os
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / "data/raw/videos"
OUT_DIR = ROOT / "data/ground_truth"
PROTOCOL = "docs/stay_protocol_v1.md"
SEQ_FRAMES = 1800

START_TYPES = ["landed", "from_hive", "climbed_on_front", "image_border", "from_crowd", "clip_start"]
END_TYPES = ["flew_off", "walked_off_front", "entered_hive", "image_border", "into_crowd", "lost", "clip_end"]
START_CENSORED = {"image_border": "image_border", "from_crowd": "crowd", "clip_start": "clip_start"}
END_CENSORED = {"image_border", "into_crowd", "lost", "clip_end"}
FLAGS = {"w": "wasp", "u": "unsure"}
COLUMNS = ["stay_id", "start_frame", "start_seq", "start_seq_frame", "start_t_s", "start_x", "start_y", "start_type",
           "start_censored", "end_frame", "end_seq", "end_seq_frame", "end_t_s", "end_x", "end_y", "end_type",
           "end_censored", "duration_s", "flags", "start_in_roi", "end_in_roi"]

HELP = """PLAY   space play/pause   - = speed down/up
STEP   , .  -1/+1 frame    < >  -10/+10 frames    j l  -1/+1 s    J L  -5/+5 s    or drag the slider
STAY   s  start: click the bee in its FIRST frame on the board, then the start-type key
       e  end:   click the bee in its LAST frame on the board, then the end-type key
          (frame 0 / last frame of the window = clip_start / clip_end, set automatically)
       w  toggle flag wasp    u  toggle flag unsure    (on the pending or the selected stay)
       c  cancel the pending action
EDIT   right-click a drawn stay to select it    g G  jump to its start / end
       e  with a stay selected and none pending: re-click its end    x x  delete the selected stay
VIEW   m  magnifier on/off   h  this help   q / Esc  quit (everything is saved already)"""


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rec", type=int, default=2123, help="recording (default 2123)")
    ap.add_argument("--seqs", type=int, nargs="+", default=[64, 65], help="consecutive sequence indices (default 64 65)")
    ap.add_argument("--pass", dest="pass_no", type=int, default=1, help="annotation pass; 2 = blind re-click (default 1)")
    ap.add_argument("--start-s", type=float, help="window start in seconds of the clip (default: clip start)")
    ap.add_argument("--end-s", type=float, help="window end in seconds of the clip (default: clip end)")
    ap.add_argument("--test-clip", action="store_true", help="required for test sequences (only after the freeze)")
    ap.add_argument("--scale", type=float, default=1.25, help="display scale (default 1.25)")
    ap.add_argument("--crop", type=int, nargs=2, default=None, metavar=("Y0", "Y1"),
                    help="rows of the portrait frame to show (default: ROI +- 180 px)")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="output folder (default data/ground_truth)")
    ap.add_argument("--self-test", action="store_true", help="check frame access and a scripted session, no window")
    return ap.parse_args(argv)


# ---------------------------------------------------------------- frames
class Clip:
    """Consecutive sequences of one recording as one frame-exact timeline; returns the cropped board strip (BGR)."""

    def __init__(self, rec, seqs, crop, cache_frames=900):
        import cv2
        self.cv2 = cv2
        if sorted(seqs) != list(range(min(seqs), max(seqs) + 1)) or list(seqs) != sorted(seqs):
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
        self.cache = OrderedDict()
        self.cache_frames = cache_frames

    def locate(self, g):
        i, local = divmod(int(g), SEQ_FRAMES)
        return i, self.seqs[i], local

    def get(self, g):
        g = int(g)
        if g in self.cache:
            self.cache.move_to_end(g)
            return self.cache[g]
        i, _, local = self.locate(g)
        cap = self.caps[i]
        if not (self.pos[i] <= local <= self.pos[i] + 90):  # far jump: seek; near: decode forward (exact and fast)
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


# ---------------------------------------------------------------- stay log
class StayLog:
    """The stays of one clip and pass; saved atomically after every change."""

    def __init__(self, csv_path, meta_path, meta):
        self.csv_path, self.meta_path, self.meta = csv_path, meta_path, meta
        self.stays = []
        if csv_path.exists():
            with open(csv_path, newline="") as f:
                for r in csv.DictReader(f):
                    self.stays.append(self._typed(r))
        if meta_path.exists():
            old = json.loads(meta_path.read_text())
            for k in ("rec", "seqs", "pass", "window_frames"):
                if old.get(k) != meta.get(k):
                    sys.exit(f"{meta_path.name}: {k} = {old.get(k)} differs from this call ({meta.get(k)}); "
                             "use the same arguments as before or another --pass")
            self.meta["sessions"] = old.get("sessions", [])
        else:
            self.meta["sessions"] = []

    @staticmethod
    def _typed(r):
        out = dict(r)
        for k in ("stay_id", "start_frame", "start_seq", "start_seq_frame", "start_x", "start_y",
                  "end_frame", "end_seq", "end_seq_frame", "end_x", "end_y"):
            out[k] = int(r[k])
        out["flags"] = [f for f in r["flags"].split(";") if f]
        return out

    def next_id(self):
        return max((s["stay_id"] for s in self.stays), default=0) + 1

    def get(self, sid):
        return next((s for s in self.stays if s["stay_id"] == sid), None)

    def add(self, stay):
        self.stays.append(stay)
        self.save()

    def remove(self, sid):
        self.stays = [s for s in self.stays if s["stay_id"] != sid]
        self.save()

    def save(self):
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.csv_path.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            for s in sorted(self.stays, key=lambda s: (s["start_frame"], s["stay_id"])):
                w.writerow({**{k: s[k] for k in COLUMNS}, "flags": ";".join(s["flags"])})
        os.replace(tmp, self.csv_path)
        self.save_meta()

    def save_meta(self):
        self.meta["n_stays"] = len(self.stays)
        self.meta["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        tmp = self.meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.meta, indent=1))
        os.replace(tmp, self.meta_path)


# ---------------------------------------------------------------- interaction (no window code: testable headless)
class Session:
    def __init__(self, clip, log, roi, window):
        self.clip, self.log, self.roi = clip, log, np.array(roi, dtype=np.float32)
        self.first, self.last = window
        self.g = self.first
        self.playing, self.speed_i = False, 2
        self.mode = "idle"  # idle | start_click | start_type | end_click | end_type | delete_confirm
        self.pending = None  # stay being built
        self.redo_end = None  # stay_id whose end is re-clicked
        self.selected = None
        self.msg = "h = help.  s = new stay at the bee's first frame on the board."
        self.show_help, self.magnifier = False, True
        self.quit = False

    SPEEDS = [0.25, 0.5, 1.0, 2.0]

    # time helpers
    def t(self, g):
        return (g - self.first) / self.clip.fps

    def seek(self, g):
        self.g = int(min(max(g, self.first), self.last))

    def in_roi(self, x, y):
        import cv2
        return cv2.pointPolygonTest(self.roi, (float(x), float(y)), False) >= 0

    def point(self, prefix, g, x, y):
        _, seq, local = self.clip.locate(g)
        return {f"{prefix}_frame": g, f"{prefix}_seq": seq, f"{prefix}_seq_frame": local,
                f"{prefix}_t_s": f"{g / self.clip.fps:.3f}", f"{prefix}_x": int(round(x)), f"{prefix}_y": int(round(y)),
                f"{prefix}_in_roi": int(self.in_roi(x, y))}

    def active(self, g):
        """Stays on the board at frame g (own clicks only, for orientation and to avoid double logging)."""
        return [s for s in self.log.stays if s["start_frame"] <= g <= s["end_frame"]]

    # input
    def on_key(self, ch):
        step = {",": -1, ".": 1, "<": -10, ">": 10, "j": -60, "l": 60, "J": -300, "L": 300}
        if self.mode in ("start_type", "end_type"):
            return self._type_key(ch)
        if self.mode == "delete_confirm":
            if ch == "x" and self.selected is not None:
                self.log.remove(self.selected)
                self.msg = f"stay {self.selected} deleted"
                self.selected = None
            else:
                self.msg = "delete cancelled"
            self.mode = "idle"
            return
        if ch in step:
            self.playing = False
            self.seek(self.g + step[ch])
        elif ch == " ":
            self.playing = not self.playing
        elif ch in "-=":
            self.speed_i = min(max(self.speed_i + (1 if ch == "=" else -1), 0), len(self.SPEEDS) - 1)
            self.msg = f"speed {self.SPEEDS[self.speed_i]}x"
        elif ch == "s":
            if self.pending is not None:
                self.msg = f"stay {self.pending['stay_id']} is still open: e = end it, c = cancel it"
                return
            self.playing, self.mode = False, "start_click"
            self.msg = "click the bee in its FIRST frame on the board"
        elif ch == "e":
            self.playing = False
            if self.pending is not None:
                self.mode, self.msg = "end_click", "click the bee in its LAST frame on the board"
            elif self.selected is not None:
                self.redo_end, self.mode = self.selected, "end_click"
                self.msg = f"re-click the end of stay {self.selected} (LAST frame on the board)"
            else:
                self.msg = "no open stay: s = start one (or right-click a stay to re-click its end)"
        elif ch in FLAGS:
            target = self.pending if self.pending is not None else self.log.get(self.selected)
            if target is None:
                self.msg = "no open or selected stay to flag"
                return
            f = FLAGS[ch]
            target["flags"] = [x for x in target["flags"] if x != f] if f in target["flags"] else target["flags"] + [f]
            if target is not self.pending:
                self.log.save()
            self.msg = f"stay {target['stay_id']} flags: {';'.join(target['flags']) or '-'}"
        elif ch == "c":
            if self.redo_end is not None:
                self.redo_end = None
            elif self.pending is not None:
                self.msg = f"stay {self.pending['stay_id']} discarded"
                self.pending = None
            self.mode = "idle"
        elif ch in "gG":
            s = self.log.get(self.selected)
            if s:
                self.playing = False
                self.seek(s["start_frame"] if ch == "g" else s["end_frame"])
        elif ch == "x":
            if self.selected is not None:
                self.mode, self.msg = "delete_confirm", f"press x again to delete stay {self.selected}"
        elif ch == "h":
            self.show_help = not self.show_help
        elif ch == "m":
            self.magnifier = not self.magnifier
        elif ch in ("q", "\x1b"):
            if self.pending is not None and ch == "q":
                self.msg = f"stay {self.pending['stay_id']} is still open (e = end, c = discard); Esc quits anyway"
                return
            self.quit = True

    def on_click(self, x, y, right=False):
        """x, y in full-resolution frame pixels."""
        if right:
            best, bd = None, 60.0
            for s in self.active(self.g):
                a = np.array([s["start_x"], s["start_y"]], float)
                b = np.array([s["end_x"], s["end_y"]], float)
                p = np.array([x, y], float)
                u = 0.0 if np.allclose(a, b) else np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
                d = float(np.linalg.norm(p - (a + u * (b - a))))
                if d < bd:
                    best, bd = s["stay_id"], d
            self.selected = best
            self.msg = f"stay {best} selected (g/G jump, e re-click end, w/u flags, x x delete)" if best else "nothing selected"
            return
        roi_note = "" if self.in_roi(x, y) else "  WARNING: point is outside the ROI"
        if self.mode == "start_click":
            self.pending = {"stay_id": self.log.next_id(), "flags": [], **self.point("start", self.g, x, y)}
            if self.g == self.first:
                self._set_start("clip_start")
                self.msg = f"stay {self.pending['stay_id']}: start = clip_start (first frame). Follow the bee, then e.{roi_note}"
            else:
                self.mode = "start_type"
                self.msg = ("start type: 1 landed  2 from_hive  3 climbed_on_front  4 image_border  5 from_crowd"
                            f"   (c cancel){roi_note}")
        elif self.mode == "end_click":
            ref = self.pending if self.redo_end is None else self.log.get(self.redo_end)
            if self.g < ref["start_frame"]:
                self.msg = f"end frame {self.g} is before the start frame {ref['start_frame']}"
                return
            self._end_pt = self.point("end", self.g, x, y)
            if self.g == self.last:
                return self._finish("clip_end", roi_note)
            self.mode = "end_type"
            self.msg = ("end type: 1 flew_off  2 walked_off_front  3 entered_hive  4 image_border  5 into_crowd  6 lost"
                        f"   (c cancel){roi_note}")

    def _type_key(self, ch):
        if ch == "c":
            if self.mode == "start_type":
                self.pending = None
            self.mode, self.redo_end, self.msg = "idle", None, "cancelled"
            return
        types = START_TYPES[:-1] if self.mode == "start_type" else END_TYPES[:-1]
        if not (ch.isdigit() and 1 <= int(ch) <= len(types)):
            return
        if self.mode == "start_type":
            self._set_start(types[int(ch) - 1])
            self.msg = f"stay {self.pending['stay_id']}: start = {self.pending['start_type']}. Follow the bee, then e."
        else:
            self._finish(types[int(ch) - 1], "")

    def _set_start(self, kind):
        self.pending["start_type"] = kind
        self.pending["start_censored"] = START_CENSORED.get(kind, "no")
        self.mode = "idle"

    def _finish(self, kind, roi_note):
        end = {**self._end_pt, "end_type": kind, "end_censored": "yes" if kind in END_CENSORED else "no"}
        if self.redo_end is not None:
            stay = self.log.get(self.redo_end)
            stay.update(end)
            stay["duration_s"] = f"{(stay['end_frame'] - stay['start_frame'] + 1) / self.clip.fps:.3f}"
            self.log.save()
            self.msg = f"stay {stay['stay_id']}: end re-clicked ({kind}), {stay['duration_s']} s{roi_note}"
            self.redo_end = None
        else:
            stay = {**self.pending, **end}
            stay["duration_s"] = f"{(stay['end_frame'] - stay['start_frame'] + 1) / self.clip.fps:.3f}"
            self.log.add(stay)
            self.msg = f"stay {stay['stay_id']} saved: {stay['start_type']} -> {kind}, {stay['duration_s']} s{roi_note}"
            self.pending = None
        self.mode = "idle"


# ---------------------------------------------------------------- drawing
def render(sess, scale, mouse=None):
    import cv2
    clip = sess.clip
    y0 = clip.crop[0]
    img = cv2.resize(clip.get(sess.g), None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)

    def P(x, y):
        return int(round(x * scale)), int(round((y - y0) * scale))

    roi = np.array([P(x, y) for x, y in sess.roi], np.int32)
    cv2.polylines(img, [roi], True, (255, 200, 0), 1, cv2.LINE_AA)
    for s in sess.active(sess.g):
        col = (255, 255, 0) if s["stay_id"] == sess.selected else (200, 200, 200)
        a, b = P(s["start_x"], s["start_y"]), P(s["end_x"], s["end_y"])
        cv2.line(img, a, b, col, 1, cv2.LINE_AA)
        cv2.circle(img, a, 5, (0, 200, 0), 1, cv2.LINE_AA)
        cv2.circle(img, b, 5, (0, 0, 230), 1, cv2.LINE_AA)
        if abs(sess.g - s["start_frame"]) <= 30:
            cv2.circle(img, a, 14, (0, 220, 0), 2, cv2.LINE_AA)
        if abs(sess.g - s["end_frame"]) <= 30:
            cv2.circle(img, b, 14, (0, 0, 255), 2, cv2.LINE_AA)
        tag = f"{s['stay_id']}" + (" W" if "wasp" in s["flags"] else "")
        cv2.putText(img, tag, (a[0] + 7, a[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    if sess.pending is not None:
        a = P(sess.pending["start_x"], sess.pending["start_y"])
        cv2.drawMarker(img, a, (0, 255, 255), cv2.MARKER_CROSS, 22, 2)
        cv2.putText(img, f"{sess.pending['stay_id']} open", (a[0] + 9, a[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 255), 1, cv2.LINE_AA)
    if sess.magnifier and mouse is not None and mouse[1] < img.shape[0]:
        mx, my = mouse
        r, z = 45, 3
        fx, fy = mx / scale, my / scale  # strip coordinates
        frame = clip.get(sess.g)
        x0, y0p = int(max(fx - r * 1.6, 0)), int(max(fy - r, 0))
        patch = frame[y0p:y0p + 2 * r, x0:x0 + int(3.2 * r)]
        if patch.size:
            patch = cv2.resize(patch, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
            cx, cy = int((fx - x0) * z), int((fy - y0p) * z)
            cv2.drawMarker(patch, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 16, 1)
            h, w = patch.shape[:2]
            ox = 5 if mx > img.shape[1] / 2 else img.shape[1] - w - 5
            img[5:5 + h, ox:ox + w] = patch
            cv2.rectangle(img, (ox, 5), (ox + w, 5 + h), (0, 255, 255), 1)
    _, seq, local = clip.locate(sess.g)
    bar = np.full((62, img.shape[1], 3), 30, np.uint8)
    state = "PLAY" if sess.playing else "pause"
    line1 = (f"frame {sess.g - sess.first}/{sess.last - sess.first}  t {sess.t(sess.g):6.2f} s  (rec{clip.rec} seq{seq:03d} "
             f"f{local:04d})  {state} {sess.SPEEDS[sess.speed_i]}x   stays {len(sess.log.stays)}  on board now "
             f"{len(sess.active(sess.g))}   pass {sess.log.meta['pass']}   [{sess.mode}]")
    cv2.putText(bar, line1, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(bar, sess.msg[:170], (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 255), 1, cv2.LINE_AA)
    img = np.vstack([img, bar])
    if sess.show_help:
        lines = HELP.split("\n")
        box = img.copy()
        cv2.rectangle(box, (10, 10), (img.shape[1] - 10, 22 * len(lines) + 24), (0, 0, 0), -1)
        img = cv2.addWeighted(box, 0.8, img, 0.2, 0)
        for i, ln in enumerate(lines):
            cv2.putText(img, ln, (22, 34 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- setup
def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def build(a):
    import cv2
    roi_all = json.loads((ROOT / "config/roi.json").read_text())
    roi = roi_all["recordings"][str(a.rec)]["polygon"]
    split = json.loads((ROOT / "splits/split_v1.json").read_text())
    is_test = a.rec == 2125 or any(s in split["blocks_rec2123"]["test"] for s in a.seqs)
    if is_test and not a.test_clip:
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
            "model_output_shown": False}
    log = StayLog(a.out / f"stays_{name}{suffix}.csv", a.out / f"stays_{name}{suffix}.meta.json", meta)
    return Session(clip, log, roi, (first, last))


def run_gui(sess, scale):
    import cv2
    win = f"stay clicker - {sess.log.meta['clip']} pass {sess.log.meta['pass']}"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    state = {"mouse": None, "slider": False}

    def on_mouse(ev, x, y, flags, _):
        state["mouse"] = (x, y)
        h = int(round((sess.clip.crop[1] - sess.clip.crop[0]) * scale))
        if y >= h:
            return
        fx, fy = x / scale, y / scale + sess.clip.crop[0]
        if ev == cv2.EVENT_LBUTTONDOWN:
            sess.on_click(fx, fy)
        elif ev == cv2.EVENT_RBUTTONDOWN:
            sess.on_click(fx, fy, right=True)
        touch()

    def on_slider(v):
        if not state["slider"]:
            sess.playing = False
            sess.seek(sess.first + v)

    cv2.setMouseCallback(win, on_mouse)
    cv2.createTrackbar("frame", win, 0, sess.last - sess.first, on_slider)
    t_start, last_event, active = time.time(), [time.time()], [0.0]

    def touch():  # labelling time = time between inputs, gaps over 60 s count as breaks
        now = time.time()
        active[0] += min(now - last_event[0], 60.0)
        last_event[0] = now

    shown = None
    while not sess.quit:
        cv2.imshow(win, render(sess, scale, state["mouse"]))
        if shown != sess.g:
            state["slider"] = True
            cv2.setTrackbarPos("frame", win, sess.g - sess.first)
            state["slider"] = False
            shown = sess.g
        delay = max(1, int(1000 / (sess.clip.fps * sess.SPEEDS[sess.speed_i]))) if sess.playing else 30
        k = cv2.waitKey(delay)
        if k != -1:
            touch()
            sess.on_key(chr(k & 0xFF))
        if sess.playing:
            step = 2 if sess.SPEEDS[sess.speed_i] > 1 else 1
            if sess.g + step > sess.last:
                sess.playing = False
            sess.seek(sess.g + step)
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()
    sess.log.meta["sessions"].append({
        "start_utc": dt.datetime.fromtimestamp(t_start, dt.timezone.utc).isoformat(timespec="seconds"),
        "wall_s": round(time.time() - t_start), "active_s": round(active[0]), "n_stays_after": len(sess.log.stays)})
    sess.log.save_meta()
    if sess.pending is not None:
        print(f"open stay {sess.pending['stay_id']} was not saved (no end clicked)")
    print(f"{len(sess.log.stays)} stays in {sess.log.csv_path.relative_to(ROOT)}")


# ---------------------------------------------------------------- self-test
def self_test(a):
    import cv2
    import random
    import shutil
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="stayclick_"))
    try:
        a.out, a.pass_no, a.start_s, a.end_s = tmp, 1, None, None
        sess = build(a)
        clip = sess.clip
        # 1) frame exactness: random access (seek, forward decode, cache) == sequential decode
        rng = random.Random(0)
        want = sorted({0, 1, 899, 1799, 1800, 1801, clip.n - 1} | {rng.randrange(clip.n) for _ in range(20)})
        order = want[:]
        rng.shuffle(order)
        got = {g: clip.get(g).copy() for g in order}
        ref, g0 = {}, 0
        for p in clip.paths:
            cap = cv2.VideoCapture(str(p))
            for local in range(SEQ_FRAMES):
                ok, fr = cap.read()
                assert ok
                if g0 + local in got:
                    ref[g0 + local] = fr[clip.crop[0]:clip.crop[1]]
            g0 += SEQ_FRAMES
        bad = [g for g in want if not np.array_equal(got[g], ref[g])]
        assert not bad, f"random access differs from sequential decode at frames {bad}"
        print(f"ok  frame access exact on {len(want)} frames (incl. seq boundary 1799/1800), fps {clip.fps:.3f}")
        # 2) scripted session
        sess.seek(0)
        sess.on_key("s"); sess.on_click(500, 900)
        assert sess.pending["start_type"] == "clip_start" and sess.pending["start_censored"] == "clip_start"
        sess.seek(119); sess.on_key("e"); sess.on_click(520, 905); sess.on_key("5")
        s1 = sess.log.get(1)
        assert s1["end_type"] == "into_crowd" and s1["end_censored"] == "yes" and s1["duration_s"] == f"{120 / clip.fps:.3f}"
        sess.seek(1795); sess.on_key("s"); sess.on_click(300, 950); sess.on_key("1"); sess.on_key("w")
        sess.seek(1810); sess.on_key("e"); sess.on_click(310, 940); sess.on_key("1")
        s2 = sess.log.get(2)
        assert (s2["start_seq"], s2["start_seq_frame"], s2["end_seq"], s2["end_seq_frame"]) == (a.seqs[0], 1795, a.seqs[1], 10)
        assert s2["flags"] == ["wasp"] and s2["start_censored"] == "no" and s2["end_censored"] == "no"
        sess.seek(3000); sess.on_key("s"); sess.on_click(700, 1000); sess.on_key("5")
        assert sess.pending["start_censored"] == "crowd"
        sess.seek(sess.last); sess.on_key("e"); sess.on_click(700, 1000)
        s3 = sess.log.get(3)
        assert s3["end_type"] == "clip_end" and sess.mode == "idle"
        sess.seek(100); sess.on_key("e")
        assert sess.mode == "idle"  # nothing open, nothing selected
        sess.seek(200); sess.on_key("s"); sess.on_click(400, 600); sess.on_key("2")  # outside ROI: warned, kept
        assert sess.pending["start_in_roi"] == 0
        sess.seek(150); sess.on_key("e"); sess.on_click(400, 900)
        assert sess.mode == "end_click" and "before the start" in sess.msg
        sess.on_key("c"); sess.on_key("c")
        assert sess.pending is None and len(sess.log.stays) == 3
        sess.seek(1800); sess.on_click(305, 945, right=True)
        assert sess.selected == 2
        sess.on_key("e"); sess.seek(1830); sess.on_click(330, 930); sess.on_key("3")
        assert sess.log.get(2)["end_type"] == "entered_hive" and sess.log.get(2)["end_frame"] == 1830
        sess.on_key("u"); assert sess.log.get(2)["flags"] == ["wasp", "unsure"]
        sess.on_key("x"); sess.on_key("x")
        assert sess.log.get(2) is None and len(sess.log.stays) == 2
        img = render(sess, a.scale, (400, 200))
        assert img.ndim == 3 and img.shape[1] == int(round(1080 * a.scale))
        # 3) round trip: reload from disk
        sess2 = build(a)
        assert [s["stay_id"] for s in sess2.log.stays] == [1, 3] and sess2.log.next_id() == 4
        rows = list(csv.DictReader(open(sess2.log.csv_path)))
        assert list(rows[0].keys()) == COLUMNS
        meta = json.loads(sess2.log.meta_path.read_text())
        assert meta["model_output_shown"] is False and meta["n_stays"] == 2
        # 4) guards
        for argv in (["--seqs", "70", "71"], ["--rec", "2125", "--seqs", "7", "8"]):
            try:
                build(parse_args(argv + ["--out", str(tmp)]))
                raise AssertionError("test clip opened without --test-clip")
            except SystemExit as e:
                assert "test sequences" in str(e)
        print("ok  scripted session: clip_start/clip_end auto, crowd censoring, seq boundary, flags, re-click end, "
              "delete, outside-ROI warning, end-before-start refused, reload, test-clip guard")
        print(f"ok  render {img.shape[1]}x{img.shape[0]} px")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    a = parse_args()
    if a.self_test:
        return self_test(a)
    sess = build(a)
    print(f"{sess.log.meta['clip']} pass {a.pass_no}: frames {sess.first}-{sess.last} "
          f"({(sess.last - sess.first + 1) / sess.clip.fps:.1f} s), {len(sess.log.stays)} stays loaded "
          f"from {sess.log.csv_path.relative_to(ROOT)}")
    run_gui(sess, a.scale)


if __name__ == "__main__":
    main()
