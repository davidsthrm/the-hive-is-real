"""Phase 4 step 2c: turn saved tracks into stays on the landing board (start, end, duration, start/end type, censoring).

Run:  .venv/bin/python scripts/33_stays.py --tracks data/tracks/V1_rec2123_seq063-065/y26s_l12_n40_s0__bytetrack_b1s
      .venv/bin/python scripts/33_stays.py --tracks <folder> --relink-gap-s 2 --relink-dist 60 --crowd-k 3
Input:  <tracks>/tracks.csv.gz + meta.json (scripts/32_track.py); the detection cache it names (neighbour counts)
        config/roi.json (ROI v1)
Output: <tracks>/stays__<setting tag>.csv   one row per predicted stay (columns below; same types as stay protocol v1)
        <tracks>/stays__<setting tag>.json  settings + counts. Both in data/ (derived from frames, git-ignored).

Rules, in this order (decision 67; docs/research/research_lingering.md section 4; values are provisional until set on V1/V2):
0. Optional cuts (22.11., tracker search; off by default): a track is split between two consecutive rows if its centroid
   jumps more than --cut-jump px (+ 0.5 px per missed frame: at 60 fps a jump to the neighbour), or, within --cut-slit-band
   px of the ROI top edge, if it was missing for >= --cut-slit-gap frames or jumps more than --cut-slit-jump px (a track
   that waits at the slit while one bee goes in and another comes out). The pieces are tracks of their own; the
   stitching below may join them again.
1. On board = mask centroid inside ROI v1 (policy rule 2, already in the track rows).
2. Flicker smoothing: on-board runs of one track separated by at most --flicker-s (off board or not detected) are one run.
3. Each run is a segment. Its start/end is "open" if the track does not cross the ROI line there (it appears or vanishes
   on the board) and it is not at the clip start/end or the image side border.
4. Re-linking (D3): an open end and an open start of another segment are joined if the start follows within
   --relink-gap-s and --relink-dist px, and the pair is unambiguous (only one candidate on either side); otherwise
   the identity is unknowable, and censoring (below) is the honest answer (evaluation plan, crowd paragraph).
   --relink-mode global (21.11., tracker search): offline tracklet stitching instead. All candidate pairs (start up to
   --relink-overlap-s before the end, i.e. a second track that started on the same bee, up to --relink-gap-s after it;
   distance <= --relink-dist + --relink-speed x gap) are solved at once by a minimum-cost assignment (lap.lapjv), cost =
   distance / allowed distance + |gap| / --relink-gap-s, so every end and start is used at most once; chains must move
   forward in time (later start and later end), which rules out loops. --relink-hive 0 keeps ends at the slit unlinked
   (a bee that went in and another that came out at the same spot are not one stay). --relink-margin M keeps a link
   only if the next-best candidate for its end and for its start costs at least M more (ambiguous links are dropped).
   The assignment is solved per independent group of candidate pairs (23.11.): the same links as one big matrix (checked
   byte-identical on V1 for four settings), but it scales to the 16-min bulk runs of Phase 5.
5. Types of the remaining open ends/starts:
   - within --hive-px of the ROI's top edge (entrance slit)         -> entered_hive / from_hive (observed)
   - >= --crowd-k other detections (conf >= --nb-conf) within --crowd-d px of the point -> into_crowd / from_crowd (censored)
   - else end = `lost` (D5: censored or ended, decided on val), start = `appeared` (observed: landed or not seen before)
   Since 30.11. part of the pipeline (decision 115: --frag-gap-s 1 --frag-dist 40 --hive-px 60 --front-px 40; off by default
   so the frozen P1 files stay reproducible; found in decision 114): --frag-gap-s/--frag-dist type an open end
   (start) as `fragment` (censored, no arrival) when another stay starts (ends) within that time and distance of it, before
   every other rule; --front-px types an open end (start) near the ROI front edge as left_board / entered_board.
   Closed ends: track crosses the ROI line -> left_board / entered_board (observed); first/last clip frame ->
   clip_start / clip_end (censored); centroid within --border-px of the image side -> image_border (censored).
Duration = (end_frame - start_frame + 1) / 59.94, as in the stay protocol.

Columns: stay_id, tracks (ids joined by ;), segments, start_frame, end_frame, duration_s, start_type, end_type,
start_censored, end_censored (0/1; `lost` is written 1 = D5 "censored", the analysis may count it as ended),
start_x, start_y, end_x, end_y (full-resolution pixels), start_neighbours, end_neighbours,
path (frame:x:y every 10 frames along the stay, so a scorer can look up the position at any frame).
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
rel = lambda p: str(p.relative_to(ROOT)) if p.resolve().is_relative_to(ROOT) else str(p)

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
ap.add_argument("--fly-speed", type=float, default=0.0, help="landing rule (stay protocol v1, decision 74): a detection is airborne "
                "while the track's median centroid speed over +-fly-window frames exceeds this (px/s in 2123 pixels; 0 = off). "
                "Airborne frames count as off the board: a stay starts with the landing ('landed') and ends with the take-off "
                "('flew_off'); a piece that is only flight leaves no stay")
ap.add_argument("--fly-window", type=int, default=3, help="half window (frames) of the median speed (default 3 = 7 frames)")
ap.add_argument("--relink-mode", choices=["unambiguous", "global"], default="unambiguous",
                help="re-linking: only unambiguous pairs (default) or global minimum-cost stitching")
ap.add_argument("--relink-overlap-s", type=float, default=0.0, help="global: a start may lie this long before the end (default 0)")
ap.add_argument("--relink-speed", type=float, default=0.0, help="global: allowed distance grows by this many px per s of gap (default 0)")
ap.add_argument("--relink-hive", type=int, choices=[0, 1], default=1, help="global: 0 = ends at the slit are never linked (default 1)")
ap.add_argument("--bee-scale", action="store_true", help="read every pixel setting as 2123 pixels and convert it to this "
                "recording by the bee length from config/roi.json (half a bee: 20 px in 2123, 30 px in 2125); off = raw pixels")
ap.add_argument("--cut-jump", type=float, default=0.0, help="split a track where its centroid jumps more than this many px "
                "in one frame (+ 0.5 px per missed frame; default 0 = off)")
ap.add_argument("--cut-slit-gap", type=int, default=0, help="split a track near the slit where it was missing for >= this many "
                "frames (default 0 = off)")
ap.add_argument("--cut-slit-jump", type=float, default=0.0, help="split a track near the slit at jumps > this many px (default 0 = off)")
ap.add_argument("--cut-contact", type=float, default=0.0, help="split a track where a contact with another track ends: both "
                "centroids were within this many px (2123 pixels; decision 103, after idTracker / DeepLabCut: cut at encounters, "
                "then link the fragments globally, e.g. with --relink-embed) (default 0 = off)")
ap.add_argument("--cut-contact-min", type=int, default=3, help="contact cut: the contact must have lasted this many frames (default 3)")
ap.add_argument("--cut-emerge", type=int, default=0, help="contact cut: 1 = also split a track where a new track starts within "
                "--cut-contact px of it (a bee coming out from under it; decision 103) (default 0)")
ap.add_argument("--hive-motion-px", type=float, default=0.0, help="an open end (start) in the --hive-px band counts as "
                "'into (out of) the hive' only if the bee moved at least this many px towards (away from) the slit in its last "
                "(first) 0.5 s, or --hive-edge-px applies; otherwise it is censored (decision 105; 2123 pixels; default 0 = off)")
ap.add_argument("--hive-edge-px", type=float, default=0.0, help="with --hive-motion-px: an end (start) this close to the slit "
                "edge counts as hive without the movement (default 0)")
ap.add_argument("--relink-embed-max", type=float, default=0.0, help="with --relink-embed and --relink-occlusion: a hidden-bee link "
                "is allowed only if the identity distance is at most this (decision 108, B1; default 0 = no check)")
ap.add_argument("--relink-occ-unique", type=int, default=0, help="1 = hidden-bee links only where unambiguous: the shared "
                "neighbour has exactly one such end and one such start and neither has another candidate (anTraX; decision 109, B5)")
ap.add_argument("--consensus-censor", type=int, default=0, help="with --consensus: 1 = both sides of a forward/backward "
                "disagreement are censored ('swap') and never re-linked, instead of becoming an open end and a new start "
                "(BiVOSIA idea; decision 108, B2)")
ap.add_argument("--cut-slit-band", type=float, default=30.0, help="'near the slit' = within this many px of the ROI top edge (default 30)")
ap.add_argument("--relink-embed", type=Path, help="global: model folder of a learned bee identity (scripts/36e_bee_identity.py); "
                "adds --relink-embed-w x appearance distance between the end and the start to the stitching cost")
ap.add_argument("--relink-embed-w", type=float, default=1.0, help="weight of the appearance distance (default 1.0)")
ap.add_argument("--relink-occlusion", type=float, default=0.0, help="global: also link an end and a later start up to this many "
                "s apart if the same other track (the witness, e.g. the bee on top) is next to both: a bee hidden under a neighbour "
                "(default 0 = off)")
ap.add_argument("--occ-witness-px", type=float, default=30.0, help="occlusion: a witness is another track within this many px (default 30)")
ap.add_argument("--occ-dist", type=float, default=60.0, help="occlusion: end and start at most this many px apart (default 60)")
ap.add_argument("--consensus", type=Path, help="a second tracking run on the same detections (e.g. 32_track.py --reverse): a "
                "track is cut wherever the second run changes its id on the same detections (rule 0)")
ap.add_argument("--relink-model", type=Path, help="global: learned link model (scripts/36f_link_model.py, model.json); the "
                "cost becomes 1 - p(same bee) for every candidate inside the gap/distance gates")
ap.add_argument("--relink-p-min", type=float, default=0.5, help="learned link model: no link below this probability (default 0.5)")
ap.add_argument("--dump-candidates", type=Path, help="write every stitching candidate (segments, frames, features) to this CSV")
ap.add_argument("--print-tag", action="store_true", help="print the output file name for these settings (pixel settings "
                "converted by --bee-scale for the tracks' recording) and stop; reads only meta.json")
ap.add_argument("--frag-gap-s", type=float, default=0.0, help="fragment rule (30.11., after the test, exploratory): an open "
                "end (start) of a stay is a track break, not an event, if another stay starts (ends) within this many s and "
                "--frag-dist px of it: the bee goes on as another piece. Typed 'fragment' (censored; a fragment start is no "
                "arrival). Checked before the slit, front and crowd rules (default 0 = off)")
ap.add_argument("--frag-dist", type=float, default=40.0, help="fragment rule: largest distance in px (2123 pixels; default 40 = 1 bee)")
ap.add_argument("--front-px", type=float, default=0.0, help="an open end (start) this close to the ROI front edge = the bee "
                "walked or flew off (on) over the front: 'left_board' / 'entered_board' (observed; 2123 pixels; default 0 = off)")
ap.add_argument("--relink-margin", type=float, default=0.0, help="global: keep a link only if every alternative for its end and "
                "its start costs at least this much more (ambiguity check; default 0 = off)")
a = ap.parse_args()

T = a.tracks if a.tracks.is_absolute() else ROOT / a.tracks
meta = json.loads((T / "meta.json").read_text())
fps, n_frames, rec, seqs = meta["fps"], meta["frames"], meta["rec"], meta["seqs"]
det_dir = ROOT / meta["detections"]               # the detection cache this tracking run used
HALF_BEE = {2123: 20, 2125: 30}                  # config/roi.json "front": half a bee length per recording (Phase 2)
if a.bee_scale and rec != 2123:                  # pixel settings are written in 2123 pixels (1 bee ~ 40 px)
    k_ = HALF_BEE[rec] / HALF_BEE[2123]
    for key in ("relink_dist", "relink_speed", "crowd_d", "hive_px", "border_px", "cut_jump", "cut_slit_jump", "cut_slit_band",
                "occ_witness_px", "occ_dist", "fly_speed", "cut_contact", "hive_motion_px", "hive_edge_px", "frag_dist", "front_px"):
        setattr(a, key, getattr(a, key) * k_)
roi = np.array(json.loads((ROOT / "config/roi.json").read_text())["recordings"][str(rec)]["polygon"], np.float32)
tag = (f"f{a.flicker_s:g}_g{a.relink_gap_s:g}_d{a.relink_dist:g}_k{a.crowd_k}_cd{a.crowd_d:g}_nc{a.nb_conf:g}"
       f"_h{a.hive_px:g}_b{a.border_px:g}" + (f"_min{a.min_s:g}" if a.min_s else "")
       + (f"_G_o{a.relink_overlap_s:g}_v{a.relink_speed:g}_hv{a.relink_hive}" if a.relink_mode == "global" else "")
       + (f"_m{a.relink_margin:g}" if a.relink_mode == "global" and a.relink_margin else "")
       + (f"_fly{a.fly_speed * (HALF_BEE[2123] / HALF_BEE[rec] if a.bee_scale else 1):g}_w{a.fly_window}" if a.fly_speed else "")
       + ("_bs" if a.bee_scale else "")
       + (f"_L{a.relink_model.parent.name}_p{a.relink_p_min:g}" if a.relink_model and a.relink_mode == "global" else "")
       + (f"_C{a.consensus.name[-12:]}" if a.consensus else "")
       + (f"_O{a.relink_occlusion:g}_w{a.occ_witness_px:g}_d{a.occ_dist:g}" if a.relink_occlusion and a.relink_mode == "global" else "")
       + ("_U" if a.relink_occ_unique and a.relink_occlusion else "") + (f"_X{a.relink_embed_max:g}" if a.relink_embed_max else "")
       + ("_cc1" if a.consensus_censor and a.consensus else "")
       + (f"_E{a.relink_embed.name}_w{a.relink_embed_w:g}" if a.relink_embed and a.relink_mode == "global" else "")
       + (f"_cj{a.cut_jump:g}" if a.cut_jump else "")
       + (f"_cc{a.cut_contact * (HALF_BEE[2123] / HALF_BEE[rec] if a.bee_scale else 1):g}_n{a.cut_contact_min}"
          + ("e" if a.cut_emerge else "") if a.cut_contact else "")
       + (f"_hm{a.hive_motion_px * (HALF_BEE[2123] / HALF_BEE[rec] if a.bee_scale else 1):g}"
          f"_he{a.hive_edge_px * (HALF_BEE[2123] / HALF_BEE[rec] if a.bee_scale else 1):g}" if a.hive_motion_px else "")
       + (f"_cs{a.cut_slit_gap}_{a.cut_slit_jump:g}_{a.cut_slit_band:g}" if a.cut_slit_gap or a.cut_slit_jump else "")
       + (f"_fr{a.frag_gap_s:g}_{a.frag_dist * (HALF_BEE[2123] / HALF_BEE[rec] if a.bee_scale else 1):g}" if a.frag_gap_s else "")
       + (f"_fp{a.front_px * (HALF_BEE[2123] / HALF_BEE[rec] if a.bee_scale else 1):g}" if a.front_px else ""))
OUT = T / f"stays__{tag}.csv"
if a.print_tag:                                   # the exact output name for these settings (36g_final_test.py, 50_share.py)
    print(OUT.name)
    sys.exit(0)
if OUT.exists() and not a.dump_candidates:        # a candidate dump alone may re-run; the stays file is never overwritten
    sys.exit(f"Stopped: {rel(OUT)} exists (same settings); never overwritten")

# ---- tracks
rows = defaultdict(list)
with gzip.open(T / "tracks.csv.gz", "rt") as fh:
    for r in csv.DictReader(fh):
        rows[int(r["track_id"])].append((int(r["frame"]), float(r["cx"]), float(r["cy"]), int(r["on_board"]), int(r["det"]),
                                         float(r["conf"]), float(r["area"])))
flick = int(round(a.flicker_s * fps))


def top_y_(x):
    (x0, y0), (x1, y1) = roi[0], roi[1]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


n_cuts = 0
swap_end, swap_start = set(), set()                     # track pieces whose end / start is a forward/backward disagreement
other = {}
if a.consensus:                                          # (frame, det) -> track id in the second run
    C_ = a.consensus if a.consensus.is_absolute() else ROOT / a.consensus
    with gzip.open(C_ / "tracks.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            other[(int(r["frame"]), int(r["det"]))] = int(r["track_id"])
contact, emerge = set(), set()                        # (track, frame): within --cut-contact of another track / a track starts next to it
if a.cut_contact:
    byf_ = defaultdict(list)
    for tid_, rs_ in rows.items():
        for r_ in rs_:
            byf_[r_[0]].append((tid_, r_[1], r_[2]))
    for f_, lst in byf_.items():
        if len(lst) < 2:
            continue
        P_ = np.array([[x_, y_] for _, x_, y_ in lst], np.float32)
        D2 = ((P_[:, None, :] - P_[None, :, :]) ** 2).sum(-1); np.fill_diagonal(D2, np.inf)
        near_ = D2 <= a.cut_contact ** 2
        for k_, (tid_, _, _) in enumerate(lst):
            if near_[k_].any():
                contact.add((tid_, f_))
        if a.cut_emerge:
            for k_, (tid_, _, _) in enumerate(lst):
                if min(r_[0] for r_ in rows[tid_]) == f_:          # this track starts here: cut its neighbours
                    for k2 in np.nonzero(near_[k_])[0]:
                        emerge.add((lst[k2][0], f_))
if a.cut_jump or a.cut_slit_gap or a.cut_slit_jump or a.consensus or a.cut_contact:   # rule 0: split tracks before the on-board runs
    band = a.cut_slit_band                                  # already in this recording's pixels (--bee-scale above)
    new_rows, nid = {}, max(rows) + 1 if rows else 1
    for tid in sorted(rows):
        rs = sorted(rows[tid]); cur = tid; piece = [rs[0]]; crun = int((tid, rs[0][0]) in contact)
        for r0, r1 in zip(rs, rs[1:]):
            g = r1[0] - r0[0]; d = float(np.hypot(r1[1] - r0[1], r1[2] - r0[2]))
            near = r0[2] - top_y_(r0[1]) <= band or r1[2] - top_y_(r1[1]) <= band
            o0, o1 = other.get((r0[0], r0[4])), other.get((r1[0], r1[4]))
            cut = (o0 is not None and o1 is not None and o0 != o1) or (a.cut_jump and d > a.cut_jump + 0.5 * (g - 1)) or \
                  (near and a.cut_slit_gap and g >= a.cut_slit_gap) or (near and a.cut_slit_jump and d > a.cut_slit_jump + 0.5 * (g - 1))
            if a.cut_contact:
                in1 = (tid, r1[0]) in contact
                cut = cut or (crun >= a.cut_contact_min and not in1) or (tid, r1[0]) in emerge
                crun = crun + 1 if in1 else 0
            if cut:
                if a.consensus_censor and o0 is not None and o1 is not None and o0 != o1:
                    swap_end.add(cur); swap_start.add(nid)
                new_rows[cur] = piece; cur = nid; nid += 1; piece = []; n_cuts += 1
            piece.append(r1)
        new_rows[cur] = piece
    rows = new_rows


def top_y(x):
    """y of the ROI's top edge at x (first two polygon points, clockwise from top-left)."""
    (x0, y0), (x1, y1) = roi[0], roi[1]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


air = set()                                             # (track, frame) of airborne detections (--fly-speed)
if a.fly_speed:
    w_ = a.fly_window
    for tid in list(rows):
        rs = sorted(rows[tid])
        if len(rs) < 2:
            continue
        f_ = np.array([r[0] for r in rs], float)
        step = np.hypot(np.diff([r[1] for r in rs]), np.diff([r[2] for r in rs])) / np.maximum(np.diff(f_), 1) * fps
        step = np.r_[step[0], step]                               # speed into each row (first row: speed out of it)
        pad = np.r_[np.full(w_, np.nan), step, np.full(w_, np.nan)]
        med = np.nanmedian(np.lib.stride_tricks.sliding_window_view(pad, 2 * w_ + 1), axis=1)
        out_ = []
        for r, m in zip(rs, med):
            if m > a.fly_speed:
                air.add((tid, r[0]))
                r = (r[0], r[1], r[2], 0) + tuple(r[4:])
            out_.append(r)
        rows[tid] = out_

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
        landed = bool(before) and (tid, before[-1][0]) in air and s[0] - before[-1][0] <= flick + 1
        flew_off = bool(after) and (tid, after[0][0]) in air and after[0][0] - e[0] <= flick + 1
        swp_s = tid in swap_start and run is runs[0] and not before
        swp_e = tid in swap_end and run is runs[-1] and not after
        segs.append(dict(tracks=[tid], start=s, end=e, crossed_in=crossed_in, crossed_out=crossed_out, landed=landed, flew_off=flew_off,
                         swap_start=swp_s, swap_end=swp_e,
                         pts=[(r[0], r[1], r[2]) for r in run], rows=run))


def closed_start(sg):
    s = sg["start"]
    if sg.get("swap_start"):
        return "swap"
    if s[0] == 0:
        return "clip_start"
    if sg.get("landed"):
        return "landed"
    if sg["crossed_in"]:
        return "entered_board"
    if s[1] < a.border_px or s[1] > 1079 - a.border_px:
        return "image_border"
    return None


def closed_end(sg):
    e = sg["end"]
    if sg.get("swap_end"):
        return "swap"
    if e[0] == n_frames - 1:
        return "clip_end"
    if sg.get("flew_off"):
        return "flew_off"
    if sg["crossed_out"]:
        return "left_board"
    if e[1] < a.border_px or e[1] > 1079 - a.border_px:
        return "image_border"
    return None


# ---- re-linking (D3): unambiguous pairs of an open end and a later open start
gap = int(round(a.relink_gap_s * fps))
open_ends = [i for i, sg in enumerate(segs) if closed_end(sg) is None]
open_starts = [j for j, sg in enumerate(segs) if closed_start(sg) is None]
_S_ord = sorted(open_starts, key=lambda j: segs[j]["start"][0])      # starts by frame: candidates by binary search, not
_S_f = np.array([segs[j]["start"][0] for j in _S_ord])               # an all-pairs loop (long runs: 10^4 x 10^4 pairs)


def starts_between(f_lo, f_hi):
    """Open starts with start frame in [f_lo, f_hi], in segment order."""
    return sorted(_S_ord[np.searchsorted(_S_f, f_lo, "left"):np.searchsorted(_S_f, f_hi, "right")])


cand_e, cand_s = defaultdict(list), defaultdict(list)
if a.relink_mode == "unambiguous":
    for i in open_ends:
        fe, xe, ye = segs[i]["end"][:3]
        for j in starts_between(fe + 1, fe + gap):
            if i == j:
                continue
            fs, xs, ys = segs[j]["start"][:3]
            if np.hypot(xs - xe, ys - ye) <= a.relink_dist:
                cand_e[i].append(j); cand_s[j].append(i)


def stitch_groups(E, Sx, ov):
    """Split the global stitching into independent groups (23.11., for 16-min runs): union-find over every pair that
    could be a candidate (gap within [-ov, gap], distance within the largest allowed distance). Pairs in different groups
    can never be linked, so solving each group's minimum-cost assignment alone gives the same links as one big matrix,
    without the E x S matrices (10^8 entries, ~10 GB, for a 32-sequence run). Experimental options that need the whole
    run at once (--relink-embed, --relink-occlusion, --dump-candidates) keep the single group."""
    if a.relink_embed or a.relink_occlusion or a.dump_candidates:
        return [(E, Sx)]
    pos_s = {j: k for k, j in enumerate(Sx)}
    parent = list(range(len(E) + len(Sx)))

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]; u = parent[u]
        return u
    dmax = a.relink_dist + max(a.relink_speed, 0.0) * gap / fps        # superset of every allowed distance
    for k, i in enumerate(E):
        fe, xe, ye = segs[i]["end"][:3]
        for j in starts_between(fe - ov, fe + gap):
            xs, ys = segs[j]["start"][1:3]
            if np.hypot(xs - xe, ys - ye) <= dmax:
                ru, rv = find(k), find(len(E) + pos_s[j])
                if ru != rv:
                    parent[ru] = rv
    groups = defaultdict(lambda: ([], []))
    for k, i in enumerate(E):
        groups[find(k)][0].append(i)
    for k, j in enumerate(Sx):
        groups[find(len(E) + k)][1].append(j)
    return [g for g in groups.values() if g[0] and g[1]]


if a.relink_mode == "unambiguous":
    nxt = {i: js[0] for i, js in cand_e.items() if len(js) == 1 and len(cand_s[js[0]]) == 1}
else:
    from ultralytics.trackers.utils.matching import linear_assignment
    ov = int(round(a.relink_overlap_s * fps))
    E_all = [i for i in open_ends if a.relink_hive or segs[i]["end"][2] - top_y(segs[i]["end"][1]) > a.hive_px]
    nxt, n_occ = {}, 0
    for E, Sx in stitch_groups(E_all, open_starts, ov):
        if not (E and Sx):
            continue
        fe = np.array([segs[i]["end"][0] for i in E]); xe = np.array([segs[i]["end"][1] for i in E]); ye = np.array([segs[i]["end"][2] for i in E])
        fs0 = np.array([segs[j]["start"][0] for j in E])
        fs = np.array([segs[j]["start"][0] for j in Sx]); xs_ = np.array([segs[j]["start"][1] for j in Sx]); ys_ = np.array([segs[j]["start"][2] for j in Sx])
        fe1 = np.array([segs[j]["end"][0] for j in Sx])
        g_ = fs[None, :] - fe[:, None]                                   # gap in frames (negative = overlap)
        dist = np.hypot(xs_[None, :] - xe[:, None], ys_[None, :] - ye[:, None])
        allow = a.relink_dist + a.relink_speed * np.maximum(g_, 0) / fps
        ok = (g_ >= -ov) & (g_ <= gap) & (dist <= allow) & (fs[None, :] > fs0[:, None]) & (fe1[None, :] > fe[:, None])
        ok &= np.array(E)[:, None] != np.array(Sx)[None, :]
        cost = np.where(ok, dist / allow + np.abs(g_) / max(gap, 1), 1e6)
        if a.relink_model or a.dump_candidates:              # learned linking (decision 84): features of every candidate
            sys.path.insert(0, str(ROOT / "src"))
            from tuersteher import linking as LK
            n_alt_e, n_alt_s = ok.sum(1), ok.sum(0)
            pairs_ = list(zip(*np.nonzero(ok)))
            F_ = [LK.features(segs[E[i_]]["rows"], segs[Sx[j_]]["rows"], fps, top_y, int(n_alt_e[i_]), int(n_alt_s[j_])) for i_, j_ in pairs_]
            if a.dump_candidates:
                with open(a.dump_candidates, "w", newline="") as fh:
                    w_ = csv.writer(fh)
                    w_.writerow(["end_seg", "start_seg", "end_track", "start_track", "end_frame", "start_frame"] + LK.NAMES)
                    for (i_, j_), f_ in zip(pairs_, F_):
                        w_.writerow([E[i_], Sx[j_], segs[E[i_]]["tracks"][0], segs[Sx[j_]]["tracks"][0], segs[E[i_]]["end"][0],
                                     segs[Sx[j_]]["start"][0]] + [round(v, 4) for v in f_])
                if OUT.exists():
                    sys.exit(f"Wrote candidates {a.dump_candidates}; {rel(OUT)} exists (same settings), not overwritten")
            if a.relink_model and pairs_:
                pr = LK.LinkModel.load(a.relink_model if a.relink_model.is_absolute() else ROOT / a.relink_model).prob(F_)
                for (i_, j_), p_ in zip(pairs_, pr):
                    cost[i_, j_] = 1 - p_ if p_ >= a.relink_p_min else 1e6
                ok = cost < 1e6
        if a.relink_occlusion:                              # a bee hidden under a neighbour: the same witness at both ends
            og = int(round(a.relink_occlusion * fps))
            byf = defaultdict(list)
            for tid_, rs_ in rows.items():
                for r_ in rs_:
                    byf[r_[0]].append((tid_, r_[1], r_[2]))

            def witnesses(f0, x0, y0, own, frames):
                w_ = set()
                for f_ in frames:
                    for tid_, x_, y_ in byf.get(f_, ()):
                        if tid_ != own and (x_ - x0) ** 2 + (y_ - y0) ** 2 <= a.occ_witness_px ** 2:
                            w_.add(tid_)
                return w_
            We = [witnesses(*segs[i]["end"][:3], segs[i]["tracks"][0], range(segs[i]["end"][0], segs[i]["end"][0] + 3)) for i in E]
            Ws = [witnesses(*segs[j]["start"][:3], segs[j]["tracks"][0], range(segs[j]["start"][0] - 2, segs[j]["start"][0] + 1)) for j in Sx]
            cand = (~ok) & (g_ > 0) & (g_ <= og) & (dist <= a.occ_dist) & (fs[None, :] > fs0[:, None]) & (fe1[None, :] > fe[:, None])
            cand &= np.array(E)[:, None] != np.array(Sx)[None, :]
            pairs_o = [(i_, j_, We[i_] & Ws[j_]) for i_, j_ in zip(*np.nonzero(cand)) if We[i_] & Ws[j_]]
            if a.relink_occ_unique:                         # decision 109: only the unambiguous 1-in / 1-out cases
                ne, ns, we_, ws_ = defaultdict(int), defaultdict(int), defaultdict(set), defaultdict(set)
                for i_, j_, w_ in pairs_o:
                    ne[i_] += 1; ns[j_] += 1
                    for x_ in w_:
                        we_[x_].add(i_); ws_[x_].add(j_)
                pairs_o = [(i_, j_, w_) for i_, j_, w_ in pairs_o if ne[i_] == 1 and ns[j_] == 1
                           and all(we_[x_] == {i_} and ws_[x_] == {j_} for x_ in w_)]
            occ_mask = np.zeros_like(ok)
            for i_, j_, _ in pairs_o:
                cost[i_, j_] = 1.5 + 0.75 * g_[i_, j_] / og + 0.75 * dist[i_, j_] / a.occ_dist   # always after normal links
                ok[i_, j_] = True; occ_mask[i_, j_] = True; n_occ += 1
        if a.relink_embed:                                  # learned bee identity: appearance distance end -> start
            sys.path.insert(0, str(ROOT / "src"))
            from tuersteher import identity as I
            from tuersteher.data import read_frames  # noqa: F401
            STRIPS = {2123: (700, 1100), 2125: (680, 1120)}
            y0s, y1s = STRIPS[rec]
            pick = lambda rr: [rr[k] for k in (0, 15, 30) if k < len(rr)]            # up to 3 frames within 0.5 s
            want_e = {i: [(r_[0], r_[4]) for r_ in pick(segs[i]["rows"][::-1])] for i in E}
            want_s = {j: [(r_[0], r_[4]) for r_ in pick(segs[j]["rows"])] for j in Sx}
            need_f = sorted({f_ for v in list(want_e.values()) + list(want_s.values()) for f_, _ in v})
            dcache, crops_, key_ = {}, [], {}
            for k_, sq in enumerate(seqs):
                fr_ = [f_ - k_ * SEQ_FRAMES for f_ in need_f if k_ * SEQ_FRAMES <= f_ < (k_ + 1) * SEQ_FRAMES]
                if not fr_:
                    continue
                with gzip.open(det_dir / f"rec{rec}_seq{sq:03d}.jsonl.gz", "rt") as fh:
                    for line in fh:
                        d_ = json.loads(line)
                        if d_["f"] in set(fr_):
                            dcache[k_ * SEQ_FRAMES + d_["f"]] = d_["dets"]
                gray = I.frames_gray(ROOT / f"data/raw/videos/rec{rec}_seq{sq:03d}.mp4", fr_, y0s, y1s - y0s)
                for f_ in fr_:
                    g_f = k_ * SEQ_FRAMES + f_
                    for (ff, dk) in {x for v in list(want_e.values()) + list(want_s.values()) for x in v if x[0] == g_f}:
                        c_ = I.crop(gray[f_], dcache[g_f][dk])
                        if c_ is not None:
                            key_[(ff, dk)] = len(crops_); crops_.append(c_)
            raw = str(a.relink_embed) == "raw"                 # untrained: aligned grey pixels (V1 AUC 0.74 / 0.69 at 0.5 / 1 s)
            if raw:
                C_ = np.asarray(crops_, np.float32).reshape(len(crops_), -1) if crops_ else np.zeros((0, 2048), np.float32)
                emb_ = C_ / (np.linalg.norm(C_, axis=1, keepdims=True) + 1e-9)
                C2 = np.asarray(crops_, np.float32)[:, ::-1, ::-1].reshape(len(crops_), -1) if crops_ else C_
                emb_r = C2 / (np.linalg.norm(C2, axis=1, keepdims=True) + 1e-9)
            else:
                emb_ = I.embed_crops(I.load(a.relink_embed if a.relink_embed.is_absolute() else ROOT / a.relink_embed), crops_)
                emb_r = emb_

            def seg_emb(v, M_):
                ix = [key_[x] for x in v if x in key_]
                if not ix:
                    return None
                e_ = M_[ix].mean(0); return e_ / (np.linalg.norm(e_) + 1e-9)
            EE = [seg_emb(want_e[i], emb_) for i in E]
            SS = [seg_emb(want_s[j], emb_) for j in Sx]; SR = [seg_emb(want_s[j], emb_r) for j in Sx]
            Z = np.zeros((len(E), len(Sx)))
            for i_, ei in enumerate(EE):
                if ei is None:
                    continue
                for j_ in np.nonzero(ok[i_])[0]:
                    if SS[j_] is not None:                      # the body axis has two directions: take the closer one
                        Z[i_, j_] = 1 - max(float(ei @ SS[j_]), float(ei @ SR[j_]))
            cost = np.where(ok, cost + a.relink_embed_w * Z, 1e6)
            if a.relink_embed_max and a.relink_occlusion:   # decision 108, B1: a hidden-bee link needs the identity check
                cost = np.where(occ_mask & (Z > a.relink_embed_max), 1e6, cost)
        m, _, _ = linear_assignment(cost, thresh=1e6 - 1)
        if a.relink_margin:                                 # ambiguity check: the runner-up must be clearly worse
            keep = []
            for i, j in m:
                alt_i = np.delete(cost[i], j).min() if cost.shape[1] > 1 else 1e6
                alt_j = np.delete(cost[:, j], i).min() if cost.shape[0] > 1 else 1e6
                if min(alt_i, alt_j) - cost[i, j] >= a.relink_margin:
                    keep.append((i, j))
            m = keep
        nxt.update({E[i]: Sx[j] for i, j in m})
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


def front_y(x):
    """y of the ROI's front (bottom) edge at x (polygon points 3 and 4, clockwise from top-left)."""
    (x0, y0), (x1, y1) = roi[3], roi[2]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def open_type(pt, kind, rws=None, frag=False):
    f, x, y, _, det = pt[:5]
    nb = neighbours(f, x, y, det)
    if frag:                                            # fragment rule: another piece starts (ends) right here
        return "fragment", nb
    if y - top_y(x) <= a.hive_px:
        hive = True
        if a.hive_motion_px and rws:                    # decision 105: ask for the movement into / out of the slit
            w_ = int(round(0.5 * fps))
            win = [r_ for r_ in rws if abs(r_[0] - f) <= w_]
            far = min(win, key=lambda r_: r_[0]) if kind == "end" else max(win, key=lambda r_: r_[0])
            # end: distance to the slit 0.5 s before minus at the end (> 0 = walked into it);
            # start: distance 0.5 s after minus at the start (> 0 = walked out of it)
            moved = (far[2] - top_y(far[1])) - (y - top_y(x))
            hive = moved >= a.hive_motion_px or y - top_y(x) <= a.hive_edge_px
        if hive:
            return ("entered_hive" if kind == "end" else "from_hive"), nb
    if a.front_px and front_y(x) - y <= a.front_px:     # over the front edge (walked or flew off / on)
        return ("left_board" if kind == "end" else "entered_board"), nb
    if nb >= a.crowd_k:
        return ("into_crowd" if kind == "end" else "from_crowd"), nb
    return ("lost" if kind == "end" else "appeared"), nb


CENSORED = {"clip_start", "clip_end", "image_border", "into_crowd", "from_crowd", "lost", "swap", "fragment"}
heads = [i for i in range(len(segs)) if i not in prev]
chains = {}
for i in heads:
    c_ = [i]
    while c_[-1] in nxt:
        c_.append(nxt[c_[-1]])
    chains[i] = c_
frag_e, frag_s = set(), set()                          # stay heads whose open end / start is a track break (--frag-gap-s)
if a.frag_gap_s:
    fg = a.frag_gap_s * fps
    E_ = np.array([segs[chains[i][-1]]["end"][:3] for i in heads], float)
    S_ = np.array([segs[i]["start"][:3] for i in heads], float)
    for k_, i in enumerate(heads):
        de = (np.abs(S_[:, 0] - E_[k_, 0]) <= fg) & (np.hypot(S_[:, 1] - E_[k_, 1], S_[:, 2] - E_[k_, 2]) <= a.frag_dist)
        de[k_] = False
        if de.any():
            frag_e.add(i)
        ds = (np.abs(E_[:, 0] - S_[k_, 0]) <= fg) & (np.hypot(E_[:, 1] - S_[k_, 1], E_[:, 2] - S_[k_, 2]) <= a.frag_dist)
        ds[k_] = False
        if ds.any():
            frag_s.add(i)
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
        st, snb = open_type(first["start"], "start", first["rows"], frag=i in frag_s)
    et, enb = (closed_end(last), None)
    if et is None:
        et, enb = open_type(last["end"], "end", last["rows"], frag=i in frag_e)
    f0, f1 = first["start"][0], last["end"][0]
    dur = (f1 - f0 + 1) / fps
    if dur < a.min_s:
        continue
    path, upto = [], -1
    for k_, c in enumerate(chain):                     # positions along the chain; an overlap hands over at the end
        stop = segs[chain[k_ + 1]]["start"][0] - 1 if k_ + 1 < len(chain) else f1
        path += [p_ for p_ in segs[c]["pts"] if upto < p_[0] <= stop]
        upto = max(upto, min(stop, segs[c]["end"][0]))
    path = [p_ for k_, p_ in enumerate(path) if k_ % 10 == 0 or k_ == len(path) - 1]
    stays.append(dict(tracks=";".join(str(t) for c in chain for t in segs[c]["tracks"]), segments=len(chain),
                      start_frame=f0, end_frame=f1, duration_s=round(dur, 3), start_type=st, end_type=et,
                      start_censored=int(st in CENSORED), end_censored=int(et in CENSORED),
                      start_x=round(first["start"][1], 1), start_y=round(first["start"][2], 1),
                      end_x=round(last["end"][1], 1), end_y=round(last["end"][2], 1),
                      start_neighbours="" if snb is None else snb, end_neighbours="" if enb is None else enb,
                      path=";".join(f"{f_}:{x_:.0f}:{y_:.0f}" for f_, x_, y_ in path)))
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
summary = {"tracks": rel(T), "date": datetime.now().isoformat(timespec="seconds"), "script": "scripts/33_stays.py",
           "settings": vars(a) | {"tracks": str(a.tracks)}, "cuts": n_cuts, "occlusion_candidates": globals().get("n_occ", 0), "segments": len(segs), "relinks": n_links, "stays": len(stays),
           "start_types": count("start_type"), "end_types": count("end_type"),
           "duration_s_all": {"p50": q(d, 50), "p90": q(d, 90), "max": q(d, 100)},
           "duration_s_uncensored": {"n": int(len(unc)), "p50": q(unc, 50), "p90": q(unc, 90), "max": q(unc, 100)}}
OUT.with_suffix(".json").write_text(json.dumps(summary, indent=1, default=str))
print(json.dumps({k: summary[k] for k in ("segments", "relinks", "stays", "start_types", "end_types", "duration_s_all", "duration_s_uncensored")}, indent=1))
print(f"Wrote {rel(OUT)}")
