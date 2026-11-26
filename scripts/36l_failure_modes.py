"""Phase 4 diagnosis: where the product pipeline (P1) fails, frame by frame, on the hand-clicked val clip V1.

Run:  .venv/bin/python scripts/36l_failure_modes.py                      P1 on V1 0-30 s, tables + figures
      .venv/bin/python scripts/36l_failure_modes.py --visuals            plus the slide visual (German, design system)
      .venv/bin/python scripts/36l_failure_modes.py --radius 15 --occ-px 30     sensitivity of the definitions
Input:  data/ground_truth/stays_V1_rec2123_seq063-065.csv (val hand stays, clicked paths), the P1 stays and tracks of
        data/tracks/V1_rec2123_seq063-065/<P1>/ (scripts/32_track.py, 33_stays.py), the detection cache of seq 063
        (scripts/31_detect_video.py). Val only: the test answers (T1, T3) are never read here.
Output: reports/tracking/failure_modes/failure_modes.json + .md (numbers only), failure_modes.png (report style);
        --visuals: reports/slides/tracking_failures.png (slide style: MT by how often a bee is occluded)

What is measured. Every frame of every hand-clicked stay in the scored window (V1 0-30 s, 167 stays after wasps; GT
positions from the clicked path with the 15-frame click lag removed, as in scripts/36_eval_stays.py) gets exactly one
label, in this order:
  (a detection, track or prediction belongs to the NEAREST clicked bee within --radius px: in a crowd a neighbour's
  own detection or track must not count for this bee)
  tracked        the stay's own prediction p* (the scorer's Hungarian match, same gate 40 px, tIoU >= 0.1, predicted
                 stays > 0.25 s) is active and belongs to the bee
  ID switch      p* is active but sits on another hand-clicked bee; or the prediction on this bee carries another
                 bee's identity (its stay is near another hand-clicked bee for >= 0.25 s while away from this one)
  drift          p* is active, off the bee, and on no other hand-clicked bee
  fragmentation  another predicted stay (not p*, never on another bee) is on the bee: a piece that was not stitched
  piece dropped  a track is on the bee but belongs to no predicted stay (<= 0.25 s, or the centroid left the board)
  detected, not tracked   a detection (conf >= --conf) is within --radius px, but no track
  occlusion      no detection within --radius px, and another hand-clicked bee within --occ-px (1 bee length)
  detection miss no detection within --radius px, and no hand-clicked bee within --occ-px (the detector missed a
                 free-standing bee)
Metrics per bee (a bee = one hand-clicked stay):
  MT (scorer)      the scorer's mostly tracked: p* covers >= 80 % of the interval in time (spatial gate at its ends)
  MT (frames)      share of frames labelled `tracked` >= 80 %: the same p*, but checked in space in every frame
  OMT visible      the same over the frames where the bee is not occluded (occlusion frames left out; a missed
                   free-standing bee still counts against the pipeline) - our project-specific "observable MT"
  OMT detected     the same over the frames with a detection on the bee: the tracking logic alone
  occlusion rate   share of bee-frames in the occlusion state (pooled), and its median per bee
  MT by occlusion  MT (scorer) for bees rarely / sometimes / often occluded
  identity loss    for every switch tracked -> ID switch / fragmentation: was the bee occluded in the second before?
                   against every 60th correctly tracked frame (base rate)
OMT is a project-specific metric defined here, not a benchmark standard. "Occluded" is a proxy from the hand clicks of
the other bees (all bees on the board in 0-30 s are clicked), never from a model; no detection + a neighbour within one
bee length = hidden or merged into the neighbour. Intervals: bootstrap over bees (2,000, seed 0; optimistic, bees of one
crowd share errors). A diagnosis on val: nothing here changes the frozen pipeline (decision 98).
"""
import argparse
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tuersteher import style  # noqa: E402

FPS = 59.94
P1 = "data/tracks/V1_rec2123_seq063-065/y26s_l12_n40_s0__bytetrack_b1s__P1"
TAG = "f0.25_g1_d20_k2_cd40_nc0.25_h25_b15_G_o0_v0_hv0_bs"
CATS = ["tracked", "ID switch", "drift", "fragmentation", "piece dropped", "detected, not tracked", "occlusion", "detection miss"]

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--tracks", type=Path, default=ROOT / P1, help="tracking run folder (default P1 on V1)")
ap.add_argument("--stays-tag", default=TAG, help="stays file tag (default the frozen P1 stays)")
ap.add_argument("--radius", type=float, default=20, help="px: a detection or prediction is on the bee within this (default 20 = half a bee)")
ap.add_argument("--occ-px", type=float, default=40, help="px: another clicked bee this close = possible occlusion (default 40 = 1 bee)")
ap.add_argument("--conf", type=float, default=0.25, help="detection confidence counted as 'detected' (default 0.25)")
ap.add_argument("--click-lag", type=int, default=15, help="frames (as the scorer, decision 83)")
ap.add_argument("--gate", type=float, default=40); ap.add_argument("--min-tiou", type=float, default=0.1)
ap.add_argument("--pred-min-s", type=float, default=0.25, help="as frozen (decision 88)")
ap.add_argument("--window-s", type=float, default=30, help="scored seconds of V1 (default 30)")
ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", type=Path, default=ROOT / "reports/tracking/failure_modes")
ap.add_argument("--visuals", action="store_true", help="also the slide visual in reports/slides/")
a = ap.parse_args()
HI = int(round(a.window_s * FPS)) - 1
rel = lambda p: str(p.relative_to(ROOT)) if p.resolve().is_relative_to(ROOT) else str(p)


# ---------------------------------------------------------------- GT and predictions (rules of scripts/36_eval_stays.py)
def unlag(wps, lag, s, e):
    fr = [w[0] for w in wps]
    play = [(k > 0 and fr[k] - fr[k - 1] == 10) or (k + 1 < len(fr) and fr[k + 1] - fr[k] == 10) for k in range(len(fr))]
    out = {}
    for w, pl in zip(wps, play):
        f = w[0] - lag if pl else w[0]
        if s < f < e:
            out[f] = (f, w[1], w[2])
    return [out[f] for f in sorted(out)]


def pos(path, f):
    fr = [p[0] for p in path]
    return float(np.interp(f, fr, [p[1] for p in path])), float(np.interp(f, fr, [p[2] for p in path]))


gt_all = []
for r in csv.DictReader(open(ROOT / "data/ground_truth/stays_V1_rec2123_seq063-065.csv", newline="")):
    if r.get("status", "done") == "open" or int(r["start_frame"]) > HI:
        continue
    s, e = int(r["start_frame"]), int(r["end_frame"])
    wps = unlag(sorted(tuple(int(v) for v in w.split(":")) for w in r["waypoints"].split(";") if w), a.click_lag, s, e)
    path = sorted([(s, float(r["start_x"]), float(r["start_y"]))] + wps + [(e, float(r["end_x"]), float(r["end_y"]))])
    gt_all.append(dict(id=int(r["stay_id"]), s=s, e=min(e, HI), path=path, wasp="wasp" in r["flags"]))

pred = []
for r in csv.DictReader(open(a.tracks / f"stays__{a.stays_tag}.csv", newline="")):
    s, e = int(r["start_frame"]), int(r["end_frame"])
    if s > HI or (e - s + 1) / FPS <= a.pred_min_s:
        continue
    path = [tuple(int(v) for v in w.split(":")) for w in r["path"].split(";") if w]
    ee = min(e, HI)
    pred.append(dict(id=int(r["stay_id"]), s=s, e=ee, path=path, tracks={int(t) for t in r["tracks"].split(";") if t},
                     ps=(float(r["start_x"]), float(r["start_y"])),
                     pe=pos(path, ee) if e > HI else (float(r["end_x"]), float(r["end_y"]))))


def tiou(g, p):
    inter = min(g["e"], p["e"]) - max(g["s"], p["s"]) + 1
    return 0.0 if inter <= 0 else inter / (max(g["e"], p["e"]) - min(g["s"], p["s"]) + 1)


def gated(g, p):
    for f, pt in ((p["s"], p["ps"]), (p["e"], p["pe"])):
        x, y = pos(g["path"], min(max(f, g["s"]), g["e"]))
        if np.hypot(x - pt[0], y - pt[1]) > a.gate:
            return False
    return True


def match(G, P):
    from ultralytics.utils.ops import linear_sum_assignment
    T = np.zeros((len(G), len(P)))
    for i, g in enumerate(G):
        for j, p in enumerate(P):
            if p["e"] >= g["s"] and p["s"] <= g["e"] and gated(g, p):
                t = tiou(g, p)
                T[i, j] = t if t >= a.min_tiou else 0
    r_, c_ = linear_sum_assignment(-T)
    return {i: j for i, j in zip(r_, c_) if T[i, j] > 0}


pm = match(gt_all, pred)                                      # predictions matched to wasps leave with them
drop = {pm[i] for i, g in enumerate(gt_all) if g["wasp"] and i in pm}
pred = [p for j, p in enumerate(pred) if j not in drop]
gt = [g for g in gt_all if not g["wasp"]]
pairs = match(gt, pred)

# ---------------------------------------------------------------- frames: GT positions, detections, tracks
gpos = {}                                                     # (gt index, frame) -> (x, y)
active = defaultdict(list)                                    # frame -> gt indices
for i, g in enumerate(gt):
    for f in range(g["s"], g["e"] + 1):
        gpos[(i, f)] = pos(g["path"], f)
        active[f].append(i)
dets = {}
with gzip.open(ROOT / "data/detections/y26s_l12_n40_s0/rec2123_seq063.jsonl.gz", "rt") as fh:
    for line in fh:
        d = json.loads(line)
        if d["f"] <= HI:
            D = np.array([[x[6], x[7], x[4]] for x in d["dets"]], np.float32).reshape(-1, 3)
            dets[d["f"]] = D[D[:, 2] >= a.conf]
trk = defaultdict(list)                                       # frame -> [(track_id, x, y)]
tpos = defaultdict(dict)                                      # track_id -> frame -> (x, y)
with gzip.open(a.tracks / "tracks.csv.gz", "rt") as fh:
    for r in csv.DictReader(fh):
        f = int(r["frame"])
        if f <= HI:
            t, x, y = int(r["track_id"]), float(r["cx"]), float(r["cy"])
            trk[f].append((t, x, y)); tpos[t][f] = (x, y)
stays_of = defaultdict(list)                                  # track_id -> predicted stays it belongs to
for j, p in enumerate(pred):
    for t in p["tracks"]:
        stays_of[t].append(j)


def ppos(j, f):
    """Position of predicted stay j at frame f: its member track there, else its path (a stitched gap), else None."""
    p = pred[j]
    if not p["s"] <= f <= p["e"]:
        return None
    pts = [tpos[t][f] for t in p["tracks"] if f in tpos[t]]
    return tuple(np.mean(pts, axis=0)) if pts else pos(p["path"], f)


near = lambda u, v, r: u is not None and np.hypot(u[0] - v[0], u[1] - v[1]) <= r
GA = {f: (np.array(ix), np.array([gpos[(k, f)] for k in ix])) for f, ix in active.items()}


def owner(pt, f):
    """The clicked bee a point (detection, track, prediction) belongs to: the nearest active one, if within --radius.
    Nearest, not 'any within the radius': in a crowd a neighbour sits closer than one bee length, and its own detection
    or track must not count for this bee (CLEAR-MOT style one-to-one assignment)."""
    if pt is None or f not in GA:
        return None
    ix, P = GA[f]
    d = np.hypot(P[:, 0] - pt[0], P[:, 1] - pt[1])
    k = int(np.argmin(d))
    return int(ix[k]) if d[k] <= a.radius else None


# a predicted stay "carries another identity" for bee i if it belongs to another clicked bee (nearest) >= 0.25 s
on_bee = defaultdict(Counter)                                 # pred j -> Counter(gt index -> frames it belongs to that bee)
for j, p in enumerate(pred):
    for f in range(p["s"], p["e"] + 1):
        o = owner(ppos(j, f), f)
        if o is not None:
            on_bee[j][o] += 1
foreign = lambda j, i: any(k != i and n >= 15 for k, n in on_bee[j].items())

# ---------------------------------------------------------------- label every bee-frame
lab = []                                                      # per bee: list of labels
state_occ, state_det = [], []                                 # per bee: boolean arrays (occluded, detected)
for i, g in enumerate(gt):
    js = pairs.get(i)
    L, O, Dt = [], [], []
    for f in range(g["s"], g["e"] + 1):
        xy = gpos[(i, f)]
        D = dets.get(f, np.zeros((0, 3)))
        det = any(owner((x, y), f) == i for x, y, _ in D)
        crowd = any(np.hypot(gpos[(k, f)][0] - xy[0], gpos[(k, f)][1] - xy[1]) <= a.occ_px for k in active[f] if k != i)
        occ = (not det) and crowd
        O.append(occ); Dt.append(det)
        q = ppos(js, f) if js is not None else None
        if q is not None:
            o = owner(q, f)
            L.append("tracked" if o == i else ("ID switch" if o is not None else "drift")); continue
        here = [t for t, x, y in trk.get(f, []) if owner((x, y), f) == i]
        if here:
            js_here = [j for t in here for j in stays_of[t] if pred[j]["s"] <= f <= pred[j]["e"]]
            if not js_here:
                L.append("piece dropped")
            else:
                L.append("ID switch" if any(foreign(j, i) for j in js_here) else "fragmentation")
            continue
        L.append("detected, not tracked" if det else ("occlusion" if occ else "detection miss"))
    lab.append(L); state_occ.append(np.array(O)); state_det.append(np.array(Dt))

# ---------------------------------------------------------------- metrics
cov_t = np.array([0.0 if i not in pairs else max(0, min(g["e"], pred[pairs[i]]["e"]) - max(g["s"], pred[pairs[i]]["s"]) + 1)
                  / (g["e"] - g["s"] + 1) for i, g in enumerate(gt)])
ok = [np.array([x == "tracked" for x in L]) for L in lab]
n_fr = np.array([len(L) for L in lab])
fr_tracked = np.array([o.mean() for o in ok])
vis = [~o for o in state_occ]
fr_vis = np.array([ok[i][vis[i]].mean() if vis[i].sum() >= 15 else np.nan for i in range(len(gt))])
fr_det = np.array([ok[i][state_det[i]].mean() if state_det[i].sum() >= 15 else np.nan for i in range(len(gt))])
occ_rate_bee = np.array([o.mean() for o in state_occ])


def summary(ix):
    ix = np.asarray(ix)
    tot = Counter(); nfr = 0
    for i in ix:
        tot.update(lab[i]); nfr += n_fr[i]
    v, dd = fr_vis[ix], fr_det[ix]
    out = dict(MT_scorer=float(np.mean(cov_t[ix] >= 0.8)), MT_frames=float(np.mean(fr_tracked[ix] >= 0.8)),
               OMT_visible=float(np.mean(v[np.isfinite(v)] >= 0.8)), OMT_detected=float(np.mean(dd[np.isfinite(dd)] >= 0.8)),
               occlusion_rate=float(sum(state_occ[i].sum() for i in ix) / nfr),
               not_detected_rate=float(sum((~state_det[i]).sum() for i in ix) / nfr))
    out.update({f"share_{c}": tot[c] / nfr for c in CATS})
    return out


allix = np.arange(len(gt))
point = summary(allix)
rng = np.random.default_rng(a.seed)
B = [summary(rng.integers(0, len(gt), len(gt))) for _ in range(a.boot)]
ci = {k: [float(np.percentile([b[k] for b in B], 2.5)), float(np.percentile([b[k] for b in B], 97.5))] for k in point}

# main cause per bee that is not mostly tracked (frames): the failure label with the most frames
cause = Counter()
for i in allix:
    if fr_tracked[i] < 0.8:
        c = Counter(x for x in lab[i] if x != "tracked")
        cause[c.most_common(1)[0][0] if c else "tracked"] += 1
# tracking by how hidden a bee is: terciles of the per-bee occlusion rate
edges = [0, 0.05, 0.25, 1.01]
by_occ = []
for lo_, hi_ in zip(edges[:-1], edges[1:]):
    ix = allix[(occ_rate_bee >= lo_) & (occ_rate_bee < hi_)]
    if len(ix):
        by_occ.append(dict(occlusion=f"{lo_:.0%}-{min(hi_, 1):.0%}", n=int(len(ix)), MT_frames=float(np.mean(fr_tracked[ix] >= 0.8)),
                           MT_scorer=float(np.mean(cov_t[ix] >= 0.8))))

# when is the identity lost? every switch tracked -> ID switch / fragmentation, against moments of correct tracking
# (every 60th correctly tracked frame): was the bee occluded in the second before (W frames)?
W = 60
ev_b, base_b = defaultdict(list), defaultdict(list)          # bee -> [occluded in the second before?]
for i, L in enumerate(lab):
    for k in range(1, len(L)):
        if L[k] in ("ID switch", "fragmentation") and L[k - 1] == "tracked":
            ev_b[i].append(bool(state_occ[i][max(0, k - W):k + 1].any()))
        elif L[k] == "tracked" and L[k - 1] == "tracked" and k % 60 == 0:
            base_b[i].append(bool(state_occ[i][max(0, k - W):k + 1].any()))
share_of = lambda dct, ix: (lambda v: float(np.mean(v)) if v else float("nan"))([x for i in ix for x in dct.get(i, [])])
onset = dict(n_losses=sum(len(v) for v in ev_b.values()), n_base=sum(len(v) for v in base_b.values()),
             occluded_before_loss=share_of(ev_b, allix), occluded_before_base=share_of(base_b, allix))
bo = [(share_of(ev_b, ix), share_of(base_b, ix)) for ix in (rng.integers(0, len(gt), len(gt)) for _ in range(a.boot))]
onset["ci95_loss"] = [float(np.nanpercentile([b[0] for b in bo], q)) for q in (2.5, 97.5)]
onset["ci95_base"] = [float(np.nanpercentile([b[1] for b in bo], q)) for q in (2.5, 97.5)]
for b in by_occ:                                              # intervals for the occlusion groups (bootstrap inside the group)
    lo_, hi_ = [float(x) for x in b["occlusion"].replace("%", "").split("-")]
    ix = allix[(occ_rate_bee >= lo_ / 100) & (occ_rate_bee < (hi_ / 100 if hi_ < 100 else 1.01))]
    bb = [np.mean(cov_t[rng.choice(ix, len(ix))] >= 0.8) for _ in range(a.boot)]
    b["MT_scorer_ci95"] = [float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))]

res = dict(clip="V1 (val, 2123 seq 063-065)", window_s=a.window_s, n_bees=len(gt), n_bee_frames=int(n_fr.sum()),
           n_pred=len(pred), radius_px=a.radius, occ_px=a.occ_px, conf=a.conf, click_lag=a.click_lag, boot=a.boot, seed=a.seed,
           tracks=rel(a.tracks), stays_tag=a.stays_tag, point=point, ci95=ci,
           n_bees_omt_visible=int(np.isfinite(fr_vis).sum()), n_bees_omt_detected=int(np.isfinite(fr_det).sum()),
           occlusion_rate_per_bee_median=float(np.median(occ_rate_bee)), main_cause_not_mt=dict(cause.most_common()),
           mt_by_occlusion=by_occ, identity_loss_after_occlusion=onset)
a.out.mkdir(parents=True, exist_ok=True)
sfx = "" if (a.radius, a.occ_px) == (20, 40) else f"_r{a.radius:g}_o{a.occ_px:g}"
(a.out / f"failure_modes{sfx}.json").write_text(json.dumps(res, indent=1))
f2 = lambda k: f"{point[k]:.2f} [{ci[k][0]:.2f}, {ci[k][1]:.2f}]"
md = [f"# Where P1 fails: every frame of every hand-clicked V1 stay (val, 0-{a.window_s:g} s)", "",
      f"Script `scripts/36l_failure_modes.py`; {len(gt)} bees, {int(n_fr.sum())} bee-frames, {len(pred)} predicted stays "
      f"(> {a.pred_min_s:g} s); radius {a.radius:g} px, occlusion = no detection + another clicked bee within {a.occ_px:g} px; "
      f"detections conf >= {a.conf:g}; click lag {a.click_lag}. Intervals: bootstrap over bees (B {a.boot}, optimistic). "
      "OMT is a project-specific metric, not a benchmark standard; occlusion is a proxy from the other bees' clicks.", "",
      "## Three numbers side by side", "",
      "| metric | value [95 %] | bees |", "|---|---|---|",
      f"| MT, scorer (time coverage of the matched prediction >= 80 %) | {f2('MT_scorer')} | {len(gt)} |",
      f"| MT, frames (the matched prediction on the bee in >= 80 % of frames) | {f2('MT_frames')} | {len(gt)} |",
      f"| **Observable MT, visible** (occlusion frames left out) | **{f2('OMT_visible')}** | {res['n_bees_omt_visible']} |",
      f"| Observable MT, detected (frames with a detection only: tracking logic alone) | {f2('OMT_detected')} | {res['n_bees_omt_detected']} |",
      f"| occlusion rate (share of bee-frames) | {f2('occlusion_rate')} | median per bee {res['occlusion_rate_per_bee_median']:.2f} |",
      f"| not detected (share of bee-frames, any reason) | {f2('not_detected_rate')} | |", "",
      "## Every bee-frame by what happened (shares sum to 1)", "", "| label | share [95 %] |", "|---|---|"] + \
     [f"| {c} | {f2('share_' + c)} |" for c in CATS] + \
     ["", "## Bees not mostly tracked (frames): main failure label", "", "| label | bees |", "|---|---|"] + \
     [f"| {k} | {v} |" for k, v in cause.most_common()] + \
     ["", "## Mostly tracked by how hidden a bee is (share of its frames occluded)", "", "| occluded | bees | MT frames | MT scorer [95 %] |",
      "|---|---|---|---|"] + [f"| {b['occlusion']} | {b['n']} | {b['MT_frames']:.2f} | {b['MT_scorer']:.2f} "
                              f"[{b['MT_scorer_ci95'][0]:.2f}, {b['MT_scorer_ci95'][1]:.2f}] |" for b in by_occ] + \
     ["", "## When is the identity lost?", "",
      f"A correctly tracked bee loses its prediction (tracked -> ID switch or fragmentation) {onset['n_losses']} times. "
      f"In the second before, the bee was occluded in **{onset['occluded_before_loss']:.0%}** "
      f"[{onset['ci95_loss'][0]:.0%}, {onset['ci95_loss'][1]:.0%}] of these losses, against "
      f"{onset['occluded_before_base']:.0%} [{onset['ci95_base'][0]:.0%}, {onset['ci95_base'][1]:.0%}] of {onset['n_base']} "
      "moments of correct tracking (every 60th tracked frame). Occlusion does not cost much while it lasts (it is a few % of "
      "the frames); it costs afterwards, when the identity comes back on the wrong bee and stays there. That is why "
      "leaving the occluded frames out (observable MT) barely raises MT."]
(a.out / f"failure_modes{sfx}.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
if sfx:
    sys.exit(0)

# ---------------------------------------------------------------- figures (from the numbers above only)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"tracked": "green", "ID switch": "ink", "drift": "rule", "fragmentation": "ink-2", "piece dropped": "rule",
       "detected, not tracked": "rule", "occlusion": "muted", "detection miss": "rule"}   # errors in greys, green = tracked
style.use("report")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.6))
left, k_lab = 0.0, 0
for c in CATS:
    v = point[f"share_{c}"]
    ax1.barh(0, v, left=left, color=style.C[COL[c]], edgecolor=style.C["paper"], height=0.5)
    if v >= 0.05:                                             # direct labels, alternating above / below the bar
        up = k_lab % 2 == 0; k_lab += 1
        ax1.text(left + v / 2, 0.3 if up else -0.3, f"{c} {v:.0%}", ha="center", va="bottom" if up else "top",
                 fontsize=9, color=style.C["ink"])
    left += v
ax1.set_xlim(0, 1); ax1.set_ylim(-0.6, 0.6); ax1.set_yticks([]); ax1.grid(False)
small = [c for c in CATS if point[f"share_{c}"] < 0.05]
ax1.set_xlabel(f"share of all bee-frames\n(light grey, unlabelled: {', '.join(small)}; together "
               f"{sum(point[f'share_{c}'] for c in small):.0%})"); ax1.set_title(f"What happens in each frame of a hand-clicked stay (V1, {len(gt)} bees)")
rows = [("MT scorer", "MT_scorer", "ink-2"), ("MT frames", "MT_frames", "ink-2"), ("OMT visible", "OMT_visible", "green"),
        ("OMT detected", "OMT_detected", "green"), ("occlusion rate", "occlusion_rate", "ink")]
for k_, (lab_, key, col) in enumerate(rows):
    y = len(rows) - 1 - k_
    style.ci(ax2, y, point[key], *ci[key], color=col)
    ax2.text(-0.03, y, lab_, ha="right", va="center", transform=ax2.get_yaxis_transform())
ax2.set_xlim(0, 1); ax2.set_yticks([]); ax2.grid(axis="y", visible=False); ax2.spines["left"].set_visible(False)
ax2.set_title("Mostly tracked, all vs. observable frames [95 %]")
fig.subplots_adjust(left=0.06, right=0.98, bottom=0.2, top=0.85)
fig.savefig(a.out / "failure_modes.png"); plt.close(fig)
print("wrote", rel(a.out / "failure_modes.md"))

if a.visuals:                                                 # slide style: German, transparent, body size
    style.use("slide")
    lab_de = {"0%-5%": "kaum verdeckt (< 5 %)", "5%-25%": "manchmal (5–25 %)", "25%-100%": "oft (≥ 25 %)"}
    fig, ax = plt.subplots(figsize=style.cm(*style.BODY_CM))
    style.comma(ax)
    for k_, b in enumerate(by_occ):
        y = len(by_occ) - 1 - k_
        style.ci(ax, y, b["MT_scorer"], *b["MT_scorer_ci95"], color="green")
        ax.text(b["MT_scorer_ci95"][1] + 0.03, y, style.pct(b["MT_scorer"]), va="center", ha="left", color=style.C["green"],
                fontweight=600)
        ax.text(-0.02, y, f"{lab_de.get(b['occlusion'], b['occlusion'])}\nn = {b['n']} Bienen", ha="right", va="center",
                color=style.C["ink"], transform=ax.get_yaxis_transform(), linespacing=1.3)
    ax.set_xlim(0, 1); ax.set_ylim(-0.6, len(by_occ) - 0.4); ax.set_yticks([]); ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.set_xlabel("ganz verfolgt (≥ 80 % des Aufenthalts) →")
    fig.subplots_adjust(left=0.36, right=0.95, top=0.95, bottom=0.36)
    fig.text(0.01, 0.015, f"V1 (Validierung), {len(gt)} Bienen; {onset['occluded_before_loss'] * 100:.0f} % der Identitätsverluste "
             f"folgen\nauf eine Verdeckung (sonst {onset['occluded_before_base'] * 100:.0f} %); 95 %-Intervall: Bootstrap über Bienen",
             color=style.C["ink-2"], ha="left", va="bottom")
    p_ = ROOT / "reports/slides/tracking_failures.png"; p_.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p_, transparent=True); plt.close(fig)
    print("visual:", rel(p_))
