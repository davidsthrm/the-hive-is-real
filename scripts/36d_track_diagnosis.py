"""Phase 4 step 3d: why tracking loses bees - coverage ceiling, oracle stitching, track deaths, hand-click lag (V1 val).

Run:  .venv/bin/python scripts/36d_track_diagnosis.py --tracks <tracking run folder> [--tracks <another> ...]
      .venv/bin/python scripts/36d_track_diagnosis.py --lag-only            only the hand-click lag estimate
Input:  data/ground_truth/stays_V1_rec2123_seq063-065.csv (val GT, clicked paths; 0-30 s scored), the detection cache
        (default detector v1, seq 063), tracks.csv.gz of each run (scripts/32_track.py)
Output: printed tables; with --out: <out>/diagnosis.json + diagnosis.md (numbers only, safe for Git)

What is measured, per hand-clicked stay of V1 0-30 s (positions from the clicked path, playback waypoints shifted back by
--click-lag frames, the hand's pursuit lag measured below):
- detection ceiling: share of the stay's frames with a cached detection (conf >= 0.25) within --radius px of the bee;
- coverage by ANY track (some track within --radius px) vs. by ONE track (the best single track), share of stays >= 80 %;
- oracle stitching ceiling: share of stays whose PURE tracklets (on this bee in >= 90 % of their frames inside the stay)
  together cover >= 80 % of it: what a perfect stitcher could reach without cutting tracklets;
- track deaths: for every track (>= 0.5 s) that ends inside the window, who takes the detection at its last position in
  the next second (an older neighbour track, a new track, nobody, or no detection there);
- hand-click lag: the shift k (frames) at which clicked positions of moving bees agree best with the nearest detection.
These are diagnoses, not tuning targets; the GT is never changed (the lag only shifts positions inside this script).
"""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FPS, HI = 59.94, int(round(30 * 59.94)) - 1
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--tracks", type=Path, nargs="*", default=[], help="tracking run folders (tracks.csv.gz)")
ap.add_argument("--dets", type=Path, default=ROOT / "data/detections/y26s_l12_n40_s0", help="detection cache (default detector v1)")
ap.add_argument("--radius", type=float, default=15, help="px: a detection or track is 'on the bee' within this distance (default 15)")
ap.add_argument("--click-lag", type=int, default=15, help="frames: playback waypoints are shifted back by this (default 15)")
ap.add_argument("--lag-only", action="store_true", help="only estimate the hand-click lag")
ap.add_argument("--out", type=Path, help="write diagnosis.json/.md here (e.g. reports/phase4/level3/diagnosis)")
a = ap.parse_args()


def load_gt(lag):
    gt = []
    for r in csv.DictReader(open(ROOT / "data/ground_truth/stays_V1_rec2123_seq063-065.csv")):
        if r.get("status", "done") == "open" or "wasp" in r["flags"] or int(r["start_frame"]) > HI:
            continue
        s, e_all = int(r["start_frame"]), int(r["end_frame"])
        wps = sorted(tuple(int(v) for v in w.split(":")) for w in r["waypoints"].split(";") if w)
        fr_ = [w[0] for w in wps]
        play = [(k > 0 and fr_[k] - fr_[k - 1] == 10) or (k + 1 < len(fr_) and fr_[k + 1] - fr_[k] == 10) for k in range(len(fr_))]
        wps = [(w[0] - lag if pl else w[0], w[1], w[2]) for w, pl in zip(wps, play)]
        wps = sorted({w[0]: w for w in wps if s < w[0] < e_all}.values())
        P = [(s, float(r["start_x"]), float(r["start_y"]))] + wps + [(e_all, float(r["end_x"]), float(r["end_y"]))]
        fr = np.arange(s, min(e_all, HI) + 1)
        gt.append(dict(id=int(r["stay_id"]), fr=fr, x=np.interp(fr, [p[0] for p in P], [p[1] for p in P]),
                       y=np.interp(fr, [p[0] for p in P], [p[2] for p in P])))
    return gt


dets = {}
with gzip.open(a.dets / "rec2123_seq063.jsonl.gz", "rt") as fh:
    for line in fh:
        d = json.loads(line)
        dets[d["f"]] = np.array([[x[6], x[7], x[4]] for x in d["dets"]], np.float32).reshape(-1, 3)
out = {"clip": "V1", "window_frames": [0, HI], "radius_px": a.radius, "click_lag_frames": a.click_lag, "runs": {}}

# ---------------------------------------------------------------- hand-click lag
raw = load_gt(0)
lag_tab = {}
for k in (-10, 0, 5, 10, 15, 20, 30):
    ds = []
    for g in raw:
        sp = np.r_[0, np.hypot(np.diff(g["x"]), np.diff(g["y"]))] * FPS
        for f, x, y, v in zip(g["fr"][::3], g["x"][::3], g["y"][::3], sp[::3]):
            ff = int(f) - k
            if v < 30 or ff < 0 or ff > HI:
                continue
            D = dets[ff][dets[ff][:, 2] >= 0.25]
            if len(D):
                ds.append(float(np.hypot(D[:, 0] - x, D[:, 1] - y).min()))
    lag_tab[k] = (float(np.median(ds)), float(np.percentile(ds, 90)), len(ds))
best_k = min(lag_tab, key=lambda k: lag_tab[k][0])
out["click_lag"] = {"moving_clicks_px_by_shift": {str(k): {"p50": v[0], "p90": v[1], "n": v[2]} for k, v in lag_tab.items()},
                    "best_shift_frames": best_k}
print(f"hand-click lag (moving bees, > 30 px/s): best shift {best_k} frames ({best_k / FPS:.2f} s); median distance to the nearest "
      f"detection {lag_tab[0][0]:.1f} px as clicked -> {lag_tab[best_k][0]:.1f} px shifted (p90 {lag_tab[0][1]:.1f} -> {lag_tab[best_k][1]:.1f})")
if a.lag_only:
    raise SystemExit

gt = load_gt(a.click_lag)
det_ok = []
for g in gt:
    hit = [len(dets[int(f)]) and (np.hypot(dets[int(f)][:, 0] - x, dets[int(f)][:, 1] - y)[dets[int(f)][:, 2] >= 0.25] <= a.radius).any()
           for f, x, y in zip(g["fr"], g["x"], g["y"])]
    det_ok.append(float(np.mean(hit)))
out["detection_ceiling"] = {"stays": len(gt), "share_stays_detected_80pct": float(np.mean(np.array(det_ok) >= 0.8))}
print(f"GT stays {len(gt)}: detected (conf >= 0.25, {a.radius:g} px) in >= 80 % of their frames: {np.mean(np.array(det_ok) >= 0.8):.0%}")

for run in a.tracks:
    T = defaultdict(dict); owner = {}
    with gzip.open(run / "tracks.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            f = int(r["frame"])
            T[int(r["track_id"])][f] = (float(r["cx"]), float(r["cy"]))
            owner[(f, int(r["det"]))] = int(r["track_id"])
    byf = defaultdict(list)
    for t, d in T.items():
        for f, p in d.items():
            if f <= HI:
                byf[f].append((t, p[0], p[1]))
    anyc, one, orc = [], [], []
    for g in gt:
        n = len(g["fr"]); near = defaultdict(set); tot = Counter()
        for f, x, y in zip(g["fr"], g["x"], g["y"]):
            for t, px, py in byf.get(int(f), []):
                tot[t] += 1
                if np.hypot(px - x, py - y) <= a.radius:
                    near[t].add(int(f))
        anyc.append(len(set().union(*near.values())) / n if near else 0)
        one.append(max((len(v) for v in near.values()), default=0) / n)
        pure = [t for t in near if len(near[t]) >= 0.9 * tot[t] and len(near[t]) >= 5]
        orc.append(len(set().union(*[set(range(min(near[t]), max(near[t]) + 1)) for t in pure])) / n if pure else 0)
    deaths = Counter()
    born = {t: min(d) for t, d in T.items()}
    for t, d in T.items():
        fe = max(d)
        if fe >= HI - 60 or len(d) < 30:
            continue
        x, y = d[fe]; got = None
        for f in range(fe + 1, fe + 61):
            D = dets.get(f)
            if D is None or not len(D):
                continue
            dd = np.hypot(D[:, 0] - x, D[:, 1] - y); k = int(np.argmin(dd))
            if dd[k] > 10:
                continue
            o = owner.get((f, k))
            if o is None:
                got = "detected, untracked"; continue
            got = "taken by a new track" if born[o] > fe else "taken by an older (neighbour) track"; break
        deaths[got or "no detection there for 1 s"] += 1
    nd = sum(deaths.values())
    res = {"any_track_80pct": float(np.mean(np.array(anyc) >= 0.8)), "one_track_80pct": float(np.mean(np.array(one) >= 0.8)),
           "oracle_pure_union_80pct": float(np.mean(np.array(orc) >= 0.8)), "track_deaths": nd,
           "deaths_by_cause": {k: v / nd for k, v in deaths.most_common()} if nd else {}}
    out["runs"][run.name] = res
    print(f"\n{run.name}: stays covered >= 80 % by ANY track {res['any_track_80pct']:.0%}, by ONE track {res['one_track_80pct']:.0%}, "
          f"oracle stitching of pure tracklets {res['oracle_pure_union_80pct']:.0%}")
    print(f"  {nd} track deaths (>= 0.5 s, inside the window): " + ", ".join(f"{k} {v:.0%}" for k, v in res["deaths_by_cause"].items()))

if a.out:
    o = a.out if a.out.is_absolute() else ROOT / a.out
    o.mkdir(parents=True, exist_ok=True)
    (o / "diagnosis.json").write_text(json.dumps(out, indent=1))
    md = ["# Tracking diagnosis on V1 (val, 0-30 s)", "", f"Radius {a.radius:g} px, click lag {a.click_lag} frames. Script: scripts/36d_track_diagnosis.py.", "",
          f"- Hand-click lag: best shift {best_k} frames; moving clicks {lag_tab[0][0]:.1f} px -> {lag_tab[best_k][0]:.1f} px from the nearest detection (median).",
          f"- Detection ceiling: {out['detection_ceiling']['share_stays_detected_80pct']:.0%} of {len(gt)} stays detected in >= 80 % of frames.", "",
          "| run | any track >= 80 % | one track >= 80 % | oracle stitching | deaths: older neighbour takes the bee |", "|---|---|---|---|---|"]
    for k, v in out["runs"].items():
        md.append(f"| {k} | {v['any_track_80pct']:.0%} | {v['one_track_80pct']:.0%} | {v['oracle_pure_union_80pct']:.0%} | "
                  f"{v['deaths_by_cause'].get('taken by an older (neighbour) track', 0):.0%} |")
    (o / "diagnosis.md").write_text("\n".join(md) + "\n")
    print("wrote", (o / "diagnosis.md").relative_to(ROOT) if o.is_relative_to(ROOT) else o / "diagnosis.md")
