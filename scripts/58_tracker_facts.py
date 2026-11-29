"""How P1 works on real data: which detections the tracker uses, what the stitching links, a spot check of those links.

Run:  .venv/bin/python scripts/58_tracker_facts.py
Input:  data/tracks/rec2123_seq063-065/<P1>/ (V1, validation: tracks.csv.gz, meta.json, the frozen stays file) and the
        detection cache that meta.json names; data/archive/identity/links/AL_pool.csv + AL_answers.jsonl (yes/no answers
        "same bee?" on TRAIN sequences, 36h) with the train tracks they refer to (data/archive/tracks/); config/roi.json,
        splits/split_v1.json
Output: reports/tracking/pipeline_facts/summary.md + summary.json   (numbers only, safe for Git)

Why: questions about the method ("how many detections enter round 2?", "how many links does the stitching make, and
are they right?") need numbers with a source. Validation and train sequences only (checked against the split), no test
data. Nothing is fitted, selected or changed: P1 is frozen (decision 98). scripts/33_stays.py runs unchanged on
temporary copies, and its V1 output must be byte-identical to the stored stays file.

Link spot check: the answers were given for the link model (decision 84), mostly on the candidates that model was least
sure about, not as a random sample of P1's links. So the share of right links is a lower-leaning estimate on train data,
and the Wilson interval treats the pairs as independent.
"""
import argparse
import contextlib
import csv
import gzip
import io
import json
import runpy
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from tuersteher.scoring import STRIP

ROOT = Path(__file__).resolve().parents[1]
P1 = "y26s_l12_n40_s0__bytetrack_b1s__P1"
P1_ARGS = ["--relink-mode", "global", "--relink-hive", "0", "--relink-dist", "20", "--bee-scale"]
V1_SEQS = (63, 64, 65)
FPS = 59.94
BEE = {2123: 40, 2125: 60}                                   # bee length in px (config/roi.json)

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--out", default="reports/tracking/pipeline_facts", help="output folder")
a = ap.parse_args()

split = json.loads((ROOT / "splits/split_v1.json").read_text())["blocks_rec2123"]
if not set(V1_SEQS) <= set(split["val"]):
    sys.exit("Stopped: V1 sequences are not validation sequences of split_v1")


def stitch(src, tmp):
    """Run the unchanged 33_stays.py with the P1 settings on a copy of a track folder; return its globals."""
    d = Path(tmp) / src.parent.name
    d.mkdir()
    for f in ("tracks.csv.gz", "meta.json"):
        shutil.copy(src / f, d / f)
    argv, sys.argv = sys.argv, ["33_stays.py", "--tracks", str(d), *P1_ARGS]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            g = runpy.run_path(str(ROOT / "scripts/33_stays.py"), run_name="__main__")
    finally:
        sys.argv = argv
    return g, d


def wilson(k, n, z=1.96):
    if not n:
        return None
    p, den = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / den, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(mid - half), float(mid + half)]


q = lambda x, p: float(np.percentile(x, p))
out = {}

# ---- 1. tracker side on V1: which detections end up in a track
V1 = ROOT / "data/tracks/rec2123_seq063-065" / P1
meta = json.loads((V1 / "meta.json").read_text())
cfg = meta["tracker_config"]
rows = {}
with gzip.open(V1 / "tracks.csv.gz", "rt") as fh:
    for r in csv.DictReader(fh):
        rows.setdefault(int(r["track_id"]), []).append((int(r["frame"]), float(r["conf"])))
conf = np.array([c for v in rows.values() for _, c in v])
length = np.array([len(v) for v in rows.values()])
per_frame = np.bincount([f for v in rows.values() for f, _ in v], minlength=meta["frames"])
gaps = np.concatenate([np.diff(sorted(f for f, _ in v)) - 1 for v in rows.values()])
gaps = gaps[gaps > 0]                                        # frames a track was missing and then found again
det = []
for s in V1_SEQS:
    with gzip.open(ROOT / meta["detections"] / f"rec2123_seq{s:03d}.jsonl.gz", "rt") as fh:
        det += [x[4] for line in fh for x in json.loads(line)["dets"]]
det = np.array(det)
if len(det) != meta["detections_in"] or len(conf) != meta["track_rows"]:
    sys.exit("Stopped: detection cache or track rows do not match the tracks' meta.json")
lo, hi, new = cfg["track_low_thresh"], cfg["track_high_thresh"], cfg["new_track_thresh"]
bands = []
for name, conf_range, pick in (("ignored", (0.0, lo), lambda c: c <= lo),
                               ("round 2 only", (lo, hi), lambda c: (c > lo) & (c < hi)),
                               ("round 1, no new track", (hi, new), lambda c: (c >= hi) & (c < new)),
                               ("round 1, may start a track", (new, 1.0), lambda c: c >= new)):
    nd, nr = int(pick(det).sum()), int(pick(conf).sum())
    bands.append(dict(band=name, conf=list(conf_range), detections=nd, detections_share=nd / len(det), used=nr,
                      used_share=nr / nd if nd else 0.0, track_rows_share=nr / len(conf)))
gate = 1 - cfg["match_thresh"]
out["V1_tracker"] = dict(
    tracks_folder=str(V1.relative_to(ROOT)), config=cfg, frames=meta["frames"], detections=len(det), track_rows=len(conf),
    rows_share_of_detections=len(conf) / len(det), track_ids=len(rows), tracked_per_frame_median=float(np.median(per_frame)),
    track_length_frames=dict(median=q(length, 50), p90=q(length, 90)),
    rows_from_round2_share=float((conf < hi).mean()),
    refound_gaps=dict(n=int(len(gaps)), median_frames=q(gaps, 50), p90_frames=q(gaps, 90), max_frames=int(gaps.max())),
    by_confidence=bands, round1_iou_needed={str(c): gate / c for c in (0.9, 0.8, 0.7, hi)})

with tempfile.TemporaryDirectory() as tmp:
    # ---- 2. stitching on V1
    G, d = stitch(V1, tmp)
    made = next(d.glob("stays__*.csv"))
    if made.read_bytes() != (V1 / made.name).read_bytes():
        sys.exit("Stopped: the re-run stays file differs from the frozen one on V1")
    segs, nxt, top_y, st = G["segs"], G["nxt"], G["top_y"], G["a"]
    in_band = lambda p: p[2] - top_y(p[1]) <= st.hive_px
    oe, os_ = G["open_ends"], G["open_starts"]
    at_slit = sum(in_band(segs[i]["end"]) for i in oe)
    lg = np.array([(segs[j]["start"][0] - segs[i]["end"][0]) / FPS for i, j in nxt.items()])
    ld = np.array([np.hypot(segs[j]["start"][1] - segs[i]["end"][1], segs[j]["start"][2] - segs[i]["end"][2])
                   for i, j in nxt.items()])
    pieces = Counter(s["segments"] for s in G["stays"])
    out["V1_stitching"] = dict(
        stays_file=str((V1 / made.name).relative_to(ROOT)), settings=dict(gap_s=st.relink_gap_s, dist_px=st.relink_dist,
        overlap_s=st.relink_overlap_s, flicker_s=st.flicker_s, min_stay_s=st.min_s, slit_band_px=st.hive_px,
        crowd_k=st.crowd_k, crowd_px=st.crowd_d, border_px=st.border_px),
        pieces=len(segs), open_ends=len(oe), open_starts=len(os_), open_ends_in_slit_band=int(at_slit), links=len(nxt),
        links_share_of_open_ends=len(nxt) / len(oe), links_share_of_open_ends_outside_slit=len(nxt) / (len(oe) - at_slit),
        link_gap_s=dict(median=q(lg, 50), p90=q(lg, 90)), link_distance_px=dict(median=q(ld, 50), p90=q(ld, 90)),
        links_start_in_slit_band=int(sum(in_band(segs[j]["start"]) for j in nxt.values())),
        links_end_in_slit_band=int(sum(in_band(segs[i]["end"]) for i in nxt)),
        links_same_track_id=int(sum(segs[i]["tracks"][-1] == segs[j]["tracks"][0] for i, j in nxt.items())),
        stays=len(G["stays"]), stays_one_piece=pieces[1], stays_several_pieces=len(G["stays"]) - pieces[1],
        max_pieces=max(pieces), start_types=dict(Counter(s["start_type"] for s in G["stays"]).most_common()),
        end_types=dict(Counter(s["end_type"] for s in G["stays"]).most_common()))

    # ---- 3. spot check of P1's links against the yes/no answers (train only)
    L = ROOT / "data/archive/identity/links"
    pool = {r["cand"]: r for r in csv.DictReader(open(L / "AL_pool.csv"))}
    ans, when = {}, []
    for line in (L / "AL_answers.jsonl").read_text().splitlines():
        e = json.loads(line)
        when.append(datetime.fromisoformat(e["utc"]))
        if e["answer"] == "Z":                                # undo
            ans.pop(e["cand"], None)
        else:
            ans[e["cand"]] = e
    seqs = sorted({int(pool[c]["seq"]) for c in ans})
    if not set(seqs) <= set(split["train"]):
        sys.exit("Stopped: answers refer to sequences that are not train sequences of split_v1")
    linked, n_links = set(), 0
    for s in seqs:
        G, _ = stitch(ROOT / f"data/archive/tracks/rec2123_seq{s:03d}-{s:03d}" / P1, tmp)
        S, N = G["segs"], G["nxt"]
        n_links += len(N)
        for c in (c for c in ans if int(pool[c]["seq"]) == s):
            r, i, j = pool[c], int(c.split("_")[1]), int(c.split("_")[2])
            same = (S[i]["tracks"][0], S[i]["end"][0], S[j]["tracks"][0], S[j]["start"][0]) == tuple(
                int(r[k]) for k in ("end_track", "end_frame", "start_track", "start_frame"))
            if not same:
                sys.exit(f"Stopped: candidate {c} does not match the rebuilt track pieces")
            if N.get(i) == j:
                linked.add(c)
table = {}
for mode in ("random", "uncertain", "all"):
    for group, want in (("linked by P1", True), ("not linked by P1", False)):
        cnt = Counter(e["answer"] for c, e in ans.items() if (c in linked) == want and mode in ("all", e["mode"]))
        n = cnt["S"] + cnt["D"] + cnt["H"]
        table.setdefault(group, {})[mode] = dict(answers=dict(cnt), same=cnt["S"], decidable=n,
                                                  share_same=cnt["S"] / n if n else None, wilson95=wilson(cnt["S"], n))
steps = [(y - x).total_seconds() for x, y in zip(when, when[1:])]
steps = [s for s in steps if s < 60]                         # longer gaps are breaks
out["link_check_train"] = dict(answers=len(ans), sequences=seqs, p1_links_in_sequences=n_links, result=table,
                               by_answer=dict(Counter(e["answer"] for e in ans.values()).most_common()),
                               by_mode=dict(Counter(e["mode"] for e in ans.values()).most_common()),
                               seconds_between_answers_median=float(np.median(steps)), minutes_answering=sum(steps) / 60)

# ---- 4. detector input strip vs. landing board
roi = json.loads((ROOT / "config/roi.json").read_text())["recordings"]
strip = {}
for rec, (y0, y1) in STRIP.items():
    p = roi[str(rec)]["polygon"]                              # top-left, top-right, bottom-right, bottom-left
    above, below = sorted([p[0][1] - y0, p[1][1] - y0]), sorted([y1 - p[2][1], y1 - p[3][1]])
    strip[str(rec)] = dict(strip_rows=[y0, y1], above_board_px=above, below_board_px=below,
                           above_bee_lengths=[v / BEE[rec] for v in above], below_bee_lengths=[v / BEE[rec] for v in below])
out["strip_vs_roi"] = strip

O = ROOT / a.out
O.mkdir(parents=True, exist_ok=True)
(O / "summary.json").write_text(json.dumps(out, indent=1))
pc = lambda x: f"{100 * x:.0f} %"
T, S_ = out["V1_tracker"], out["V1_stitching"]
M = ["# Tracker and stitching facts (P1, validation and train only)", "",
     "Generated by `scripts/58_tracker_facts.py`. Descriptive; nothing fitted or changed (pipeline frozen, decision 98).", "",
     "## 1. Which detections end up in a track (V1, 90 s, 5,400 frames)", "",
     f"{T['detections']:,} detections (confidence ≥ 0.05), {T['track_rows']:,} track rows ({pc(T['rows_share_of_detections'])}), "
     f"{T['track_ids']:,} track IDs, median {T['tracked_per_frame_median']:.0f} tracked bees per frame. Track length: median "
     f"{T['track_length_frames']['median']:.0f} frames, p90 {T['track_length_frames']['p90']:.0f}. "
     f"Rows assigned in round 2: **{100 * T['rows_from_round2_share']:.1f} %**. Tracks found again after a gap: "
     f"{T['refound_gaps']['n']:,} gaps, median {T['refound_gaps']['median_frames']:.0f} frames, p90 "
     f"{T['refound_gaps']['p90_frames']:.0f}.", "",
     "| confidence | role | share of detections | of these used | share of track rows |", "|---|---|---|---|---|"]
for b in T["by_confidence"]:
    M.append(f"| {b['conf'][0]:g}–{b['conf'][1]:g} | {b['band']} | {pc(b['detections_share'])} | {pc(b['used_share'])} | "
             f"{100 * b['track_rows_share']:.1f} % |")
M += ["", "Round 1 accepts IoU × confidence ≥ 0.3, so the IoU needed is: " +
      ", ".join(f"conf {c} → {v:.2f}" for c, v in T["round1_iou_needed"].items()) + ". Round 2 needs IoU ≥ 0.5.", "",
      "## 2. Stitching on V1", "",
      f"- {S_['pieces']:,} track pieces on the board, {S_['open_ends']:,} open ends, {S_['open_starts']:,} open starts",
      f"- {S_['open_ends_in_slit_band']} open ends lie in the slit band and are never extended",
      f"- **{S_['links']} links** = {pc(S_['links_share_of_open_ends'])} of all open ends, "
      f"{pc(S_['links_share_of_open_ends_outside_slit'])} of those outside the slit band",
      f"- link gap: median {S_['link_gap_s']['median']:.2f} s, p90 {S_['link_gap_s']['p90']:.2f} s; distance: median "
      f"{S_['link_distance_px']['median']:.1f} px, p90 {S_['link_distance_px']['p90']:.1f} px",
      f"- {S_['links'] - S_['links_same_track_id']} links join two track IDs, {S_['links_same_track_id']} two pieces of one ID",
      f"- {S_['links_start_in_slit_band']} links attach to a start inside the slit band (only *ends* are excluded there)",
      f"- {S_['stays']:,} stays: {S_['stays_one_piece']} of one piece, {S_['stays_several_pieces']} of several "
      f"(max {S_['max_pieces']})",
      "- start types: " + ", ".join(f"{k} {v}" for k, v in S_["start_types"].items()), "",
      "## 3. Spot check: are P1's links the same bee? (train sequences, hand answers)", "",
      f"{out['link_check_train']['answers']} answers on {len(seqs)} train sequences. Same bee among the decidable answers "
      "(same / different / went into the hive; flying and unclear left out), Wilson 95 % interval.", "",
      "| pairs | all answers | asked at random | asked because the link model was unsure |", "|---|---|---|---|"]
for group, v in table.items():
    cell = lambda e: (f"{e['same']} / {e['decidable']} = {pc(e['share_same'])} [{100 * e['wilson95'][0]:.0f}–"
                      f"{100 * e['wilson95'][1]:.0f}]") if e["decidable"] else "–"
    M.append(f"| {group} | {cell(v['all'])} | {cell(v['random'])} | {cell(v['uncertain'])} |")
c = table["linked by P1"]["all"]["answers"]
lc = out["link_check_train"]
M += ["", "All answers: " + ", ".join(f"{k} {v}" for k, v in lc["by_answer"].items()) +
      " (S same, D different, H into the hive, F flying, U unclear); asked " +
      ", ".join(f"{k} {v}" for k, v in lc["by_mode"].items()) +
      f". Median {lc['seconds_between_answers_median']:.0f} s between two answers, about {lc['minutes_answering']:.0f} min "
      "of answering (pauses of 60 s or more left out)."]
M += ["", f"P1-linked pairs: {c.get('F', 0)} answered 'flying' and {c.get('U', 0)} 'unclear' besides the decidable ones. "
      "Read with care: mostly uncertainty-sampled (likely pessimistic), small n, train data, one annotator.", "",
      "## 4. Detector input strip vs. landing board", "",
      "| recording | strip rows | strip above the board | strip below the board |", "|---|---|---|---|"]
for rec, v in strip.items():
    span = lambda x, d: f"{x[0]:.{d}f}" if x[0] == x[1] else f"{x[0]:.{d}f}–{x[1]:.{d}f}"
    f = lambda px, bl: f"{span(px, 0)} px ({span(bl, 1)} bee lengths)"
    M.append(f"| {rec} | {v['strip_rows'][0]}–{v['strip_rows'][1]} | {f(v['above_board_px'], v['above_bee_lengths'])} | "
             f"{f(v['below_board_px'], v['below_bee_lengths'])} |")
M.append("")
(O / "summary.md").write_text("\n".join(M))
print("\n".join(M))
