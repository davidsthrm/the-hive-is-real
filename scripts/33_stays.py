"""Phase 4 step 2c: turn saved tracks into stays on the landing board (start, end, duration, start/end type, censoring).

Run:  .venv/bin/python scripts/33_stays.py --tracks data/tracks/V1_rec2123_seq063-065/y26s_l12_n40_s0__bytetrack_b1s
      .venv/bin/python scripts/33_stays.py --tracks <folder> --relink-gap-s 2 --relink-dist 60 --crowd-k 3
Input:  <tracks>/tracks.csv.gz + meta.json (scripts/32_track.py); the detection cache it names (neighbour counts)
        config/roi.json (ROI v1)
Output: <tracks>/stays__<setting tag>.csv   one row per predicted stay (columns below; same types as stay protocol v1)
        <tracks>/stays__<setting tag>.json  settings + counts. Both in data/ (derived from frames, git-ignored).

Rules, in this order (decision 67; docs/research/research_lingering.md section 4; values are provisional until set on V1/V2):
1. On board = mask centroid inside ROI v1 (policy rule 2, already in the track rows).
2. Flicker smoothing: on-board runs of one track separated by at most --flicker-s (off board or not detected) are one run.
3. Each run is a segment. Its start/end is "open" if the track does not cross the ROI line there (it appears or vanishes
   on the board) and it is not at the clip start/end or the image side border.
4. Re-linking (D3): an open end and an open start of another segment are joined if the start follows within
   --relink-gap-s and --relink-dist px, and the pair is unambiguous (only one candidate on either side); otherwise
   the identity is unknowable, and censoring (below) is the honest answer (evaluation plan, crowd paragraph).
5. Types of the remaining open ends/starts:
   - within --hive-px of the ROI's top edge (entrance slit)         -> entered_hive / from_hive (observed)
   - >= --crowd-k other detections (conf >= --nb-conf) within --crowd-d px of the point -> into_crowd / from_crowd (censored)
   - else end = `lost` (D5: censored or ended, decided on val), start = `appeared` (observed: landed or not seen before)
   Closed ends: track crosses the ROI line -> left_board / entered_board (observed); first/last clip frame ->
   clip_start / clip_end (censored); centroid within --border-px of the image side -> image_border (censored).
Duration = (end_frame - start_frame + 1) / 59.94, as in the stay protocol.

Columns: stay_id, tracks (ids joined by ;), segments, start_frame, end_frame, duration_s, start_type, end_type,
start_censored, end_censored (0/1; `lost` is written 1 = D5 "censored", the analysis may count it as ended),
start_x, start_y, end_x, end_y (full-resolution pixels), start_neighbours, end_neighbours.
"""
import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEQ_FRAMES = 1800

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--tracks", type=Path, required=True, help="output folder of scripts/32_track.py")
ap.add_argument("--flicker-s", type=float, default=0.25, help="merge on-board runs of one track up to this gap (default 0.25 s)")
ap.add_argument("--relink-gap-s", type=float, default=1.0, help="re-linking: max time between end and start (default 1.0 s)")
ap.add_argument("--relink-dist", type=float, default=40, help="re-linking: max distance in px (default 40 = ~1 bee length in 2123)")
ap.add_argument("--crowd-k", type=int, default=2, help="crowd rule: at least k other detections nearby (default 2, decision 67)")
ap.add_argument("--crowd-d", type=float, default=40, help="crowd rule: within d px (default 40 = ~1 bee length in 2123)")
ap.add_argument("--nb-conf", type=float, default=0.25, help="crowd rule: detections from this confidence count (default 0.25)")
ap.add_argument("--hive-px", type=float, default=25, help="open end/start this close to the ROI top edge = hive (default 25 px)")
ap.add_argument("--border-px", type=float, default=15, help="centroid this close to the image side = image_border (default 15 px)")
ap.add_argument("--min-s", type=float, default=0.0, help="drop stays shorter than this (default 0 = keep all)")
a = ap.parse_args()

T = a.tracks if a.tracks.is_absolute() else ROOT / a.tracks
meta = json.loads((T / "meta.json").read_text())
fps, n_frames, rec, seqs = meta["fps"], meta["frames"], meta["rec"], meta["seqs"]
roi = np.array(json.loads((ROOT / "config/roi.json").read_text())["recordings"][str(rec)]["polygon"], np.float32)
tag = (f"f{a.flicker_s:g}_g{a.relink_gap_s:g}_d{a.relink_dist:g}_k{a.crowd_k}_cd{a.crowd_d:g}_nc{a.nb_conf:g}"
       f"_h{a.hive_px:g}_b{a.border_px:g}" + (f"_min{a.min_s:g}" if a.min_s else ""))
OUT = T / f"stays__{tag}.csv"
if OUT.exists():
    sys.exit(f"Stopped: {OUT.relative_to(ROOT)} exists (same settings); never overwritten")

# ---- tracks
rows = defaultdict(list)
with gzip.open(T / "tracks.csv.gz", "rt") as fh:
    for r in csv.DictReader(fh):
        rows[int(r["track_id"])].append((int(r["frame"]), float(r["cx"]), float(r["cy"]), int(r["on_board"]), int(r["det"])))
flick = int(round(a.flicker_s * fps))


def top_y(x):
    """y of the ROI's top edge at x (first two polygon points, clockwise from top-left)."""
    (x0, y0), (x1, y1) = roi[0], roi[1]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


segs = []  # dict per on-board run
for tid, rs in rows.items():
    rs.sort()
    on = [r for r in rs if r[3]]
    if not on:
        continue
    runs, cur = [], [on[0]]
    for r in on[1:]:
        if r[0] - cur[-1][0] - 1 <= flick:
            cur.append(r)
        else:
            runs.append(cur); cur = [r]
    runs.append(cur)
    for run in runs:
        s, e = run[0], run[-1]
        before = [r for r in rs if r[0] < s[0]]
        after = [r for r in rs if r[0] > e[0]]
        # the track is seen off board right before / after the run (within the flicker gap) -> it crossed the ROI line
        crossed_in = bool(before) and not before[-1][3] and s[0] - before[-1][0] <= flick + 1
        crossed_out = bool(after) and not after[0][3] and after[0][0] - e[0] <= flick + 1
        segs.append(dict(tracks=[tid], start=s, end=e, crossed_in=crossed_in, crossed_out=crossed_out))


def closed_start(sg):
    s = sg["start"]
    if s[0] == 0:
        return "clip_start"
    if sg["crossed_in"]:
        return "entered_board"
    if s[1] < a.border_px or s[1] > 1079 - a.border_px:
        return "image_border"
    return None


def closed_end(sg):
    e = sg["end"]
    if e[0] == n_frames - 1:
        return "clip_end"
    if sg["crossed_out"]:
        return "left_board"
    if e[1] < a.border_px or e[1] > 1079 - a.border_px:
        return "image_border"
    return None


# ---- re-linking (D3): unambiguous pairs of an open end and a later open start
gap = int(round(a.relink_gap_s * fps))
open_ends = [i for i, sg in enumerate(segs) if closed_end(sg) is None]
open_starts = [j for j, sg in enumerate(segs) if closed_start(sg) is None]
cand_e, cand_s = defaultdict(list), defaultdict(list)
for i in open_ends:
    fe, xe, ye = segs[i]["end"][:3]
    for j in open_starts:
        if i == j:
            continue
        fs, xs, ys = segs[j]["start"][:3]
        if 0 < fs - fe <= gap and np.hypot(xs - xe, ys - ye) <= a.relink_dist:
            cand_e[i].append(j); cand_s[j].append(i)
nxt = {i: js[0] for i, js in cand_e.items() if len(js) == 1 and len(cand_s[js[0]]) == 1}
prev = {j: i for i, j in nxt.items()}
n_links = len(nxt)

# ---- neighbours from the detection cache (only frames that are needed)
need = set()
for i, sg in enumerate(segs):
    if i not in prev:
        need.add(sg["start"][0])
    if i not in nxt:
        need.add(sg["end"][0])
det_dir = ROOT / meta["detections"]
pts = {}
for k, s in enumerate(seqs):
    with gzip.open(det_dir / f"rec{rec}_seq{s:03d}.jsonl.gz", "rt") as fh:
        for line in fh:
            d = json.loads(line)
            g = k * SEQ_FRAMES + d["f"]
            if g in need:
                pts[g] = np.array([[x[6], x[7], x[4]] for x in d["dets"]], np.float32).reshape(-1, 3)


def neighbours(frame, x, y, det):
    p = pts[frame]
    keep = p[:, 2] >= a.nb_conf
    keep[det] = False                       # not the bee itself
    return int((np.hypot(p[keep, 0] - x, p[keep, 1] - y) <= a.crowd_d).sum())


def open_type(pt, kind):
    f, x, y, _, det = pt
    nb = neighbours(f, x, y, det)
    if y - top_y(x) <= a.hive_px:
        return ("entered_hive" if kind == "end" else "from_hive"), nb
    if nb >= a.crowd_k:
        return ("into_crowd" if kind == "end" else "from_crowd"), nb
    return ("lost" if kind == "end" else "appeared"), nb


CENSORED = {"clip_start", "clip_end", "image_border", "into_crowd", "from_crowd", "lost"}
stays = []
for i in range(len(segs)):
    if i in prev:
        continue
    chain = [i]
    while chain[-1] in nxt:
        chain.append(nxt[chain[-1]])
    first, last = segs[chain[0]], segs[chain[-1]]
    st, snb = (closed_start(first), None)
    if st is None:
        st, snb = open_type(first["start"], "start")
    et, enb = (closed_end(last), None)
    if et is None:
        et, enb = open_type(last["end"], "end")
    f0, f1 = first["start"][0], last["end"][0]
    dur = (f1 - f0 + 1) / fps
    if dur < a.min_s:
        continue
    stays.append(dict(tracks=";".join(str(t) for c in chain for t in segs[c]["tracks"]), segments=len(chain),
                      start_frame=f0, end_frame=f1, duration_s=round(dur, 3), start_type=st, end_type=et,
                      start_censored=int(st in CENSORED), end_censored=int(et in CENSORED),
                      start_x=round(first["start"][1], 1), start_y=round(first["start"][2], 1),
                      end_x=round(last["end"][1], 1), end_y=round(last["end"][2], 1),
                      start_neighbours="" if snb is None else snb, end_neighbours="" if enb is None else enb))
stays.sort(key=lambda s: (s["start_frame"], s["start_x"]))
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["stay_id"] + list(stays[0]))
    w.writeheader()
    for k, s in enumerate(stays, 1):
        w.writerow({"stay_id": k, **s})

count = lambda key: {t: sum(s[key] == t for s in stays) for t in sorted({s[key] for s in stays})}
d = np.array([s["duration_s"] for s in stays])
unc = np.array([s["duration_s"] for s in stays if not s["start_censored"] and not s["end_censored"]])
q = lambda x, p: round(float(np.percentile(x, p)), 2) if len(x) else None
summary = {"tracks": str(T.relative_to(ROOT)), "date": datetime.now().isoformat(timespec="seconds"), "script": "scripts/33_stays.py",
           "settings": vars(a) | {"tracks": str(a.tracks)}, "segments": len(segs), "relinks": n_links, "stays": len(stays),
           "start_types": count("start_type"), "end_types": count("end_type"),
           "duration_s_all": {"p50": q(d, 50), "p90": q(d, 90), "max": q(d, 100)},
           "duration_s_uncensored": {"n": int(len(unc)), "p50": q(unc, 50), "p90": q(unc, 90), "max": q(unc, 100)}}
OUT.with_suffix(".json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: summary[k] for k in ("segments", "relinks", "stays", "start_types", "end_types", "duration_s_all", "duration_s_uncensored")}, indent=1))
print(f"Wrote {OUT.relative_to(ROOT)}")
