"""Phase 4 step 3c: broad tracker + stitching search on the V1 val clip (Level-3 scorer), staged, in parallel.

Run:  .venv/bin/python scripts/36c_tracker_search.py --stage trackers --work <scratch folder>
      .venv/bin/python scripts/36c_tracker_search.py --stage stitching --work <scratch folder> --top 8
      .venv/bin/python scripts/36c_tracker_search.py --stage stays --work <scratch folder> --top 6
      .venv/bin/python scripts/36c_tracker_search.py --stage cuts --work <scratch folder>
Input:  data/detections/y26s_l12_n40_s0/ (detector v1 cache), data/ground_truth/stays_V1_*.csv (val GT, 0-30 s)
Output: <work>/V1_rec2123_seq063-065/<run>/tracks.csv.gz + stays__*.csv   (derived from frames: work folder, not Git)
        <work>/scores/<id>.json                                         Level-3 score of every combination
        reports/phase4/level3/search_V1/<stage>.csv                     one row per combination (numbers only, Git)

Stages (each reads the previous stage's table to pick its top runs; ranking key = mostly tracked without over-merging,
i.e. coverage >= 80 % by one predicted stay and temporal IoU >= 0.5, then lingering F1):
- trackers:  every built-in Ultralytics tracker (ByteTrack, OC-SORT, Deep OC-SORT without ReID, BoT-SORT without ReID
             or GMC, TrackTrack, FastTrack) and the own centroid tracker (centroid or mask-IoU association) over
             thresholds, match thresholds and buffers; each with three ways of re-linking (unambiguous, global
             moderate, global long).
- stitching: the top --top tracking runs x a grid of global stitching settings (gap, distance, overlap, speed, slit).
- stays:     the top --top (run, stitching) pairs x flicker smoothing and minimum stay length.
- cuts:      (22.11.) the two best pipelines' trackers, P1 = ByteTrack (0.6 / 0.7 / 0.7, buffer 1 s) and P2 = own centroid
             tracker (gate 8 px, confirmed after 3 frames), x track cutting in 33_stays.py (jump cut 0 / 6 / 8 px; slit cut:
             none, gap >= 2 frames within 30 px of the slit, gap >= 3 frames or jump > 4 px within 40 px) x four tight
             stitching settings. The cuts turn mixed tracklets into pure pieces (V1 diagnosis: a track jumps to the
             neighbour, or waits at the slit while one bee goes in and another comes out) for the stitching to re-join.
Only V1 (val) is scored; test clips are refused by the scorer. Tracking runs cover clip frames 0-1979 (33 s), enough
for the 0-30 s window (the scorer cuts there and censors running stays at their real position since 21.11.).

Why this way: the V1 diagnosis (21.11.) showed the bee is covered by some track in 82-92 % of stays but by one track in
only 22-25 %: identity breaks into pieces. Thresholds, association and offline stitching all act on that, so the search
covers all three, cheap first (tracker sweep with 3 stitching settings), then deeper where it pays off.
Overfitting guard: ~170 GT stays from one clip; finalists are checked separately (bootstrap, board halves).
"""
import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--stage", choices=["trackers", "stitching", "stays", "cuts"], required=True)
ap.add_argument("--work", type=Path, required=True, help="folder for tracks, stays and score files (outside data/)")
ap.add_argument("--top", type=int, default=8, help="how many of the previous stage's best go on (default 8)")
ap.add_argument("--workers", type=int, default=10, help="parallel processes (default 10)")
ap.add_argument("--boot", type=int, default=50, help="bootstrap resamples per score during the search (default 50)")
ap.add_argument("--max-frames", type=int, default=1980, help="tracked frames (default 1980 = V1 0-33 s)")
ap.add_argument("--add-run", nargs="*", default=[], metavar="TRACKER:BUFFER:k=v,k=v",
                help="stitching stage: extra tracking runs to include (created if missing), e.g. tracktrack:5.5:track_high_thresh=0.68")
a = ap.parse_args()

PY = str(ROOT / ".venv/bin/python")
SPAN = "V1_rec2123_seq063-065"
OUTD = ROOT / "reports/phase4/level3/search_V1"
SC = a.work / "scores"
for d in (OUTD, SC):
    d.mkdir(parents=True, exist_ok=True)
DET = "y26s_l12_n40_s0"
KEYS = ["mostly_tracked_tiou50", "mostly_tracked", "mostly_lost", "matched_tiou50", "fragmentation_median", "n_pred", "F1", "P", "R",
        "AP", "km_share_pred", "km_share_true", "km_share_diff", "dwell_abs_err_median", "dwell_n", "start_abs_err_median",
        "end_abs_err_median", "km_known_true", "km_known_pred", "km_known_diff"]


ENV = {**os.environ, **{k: "1" for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                         "TORCH_NUM_THREADS")}}   # one thread per process: the workers are the parallelism


def run(cmd):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=ENV)
    return r.returncode, r.stdout + r.stderr


# ---------------------------------------------------------------- tracking configs
def tracker_grid():
    G = []
    for hi, m, b in itertools.product([0.25, 0.4, 0.5, 0.6], [0.7, 0.8, 0.9], [1, 3]):
        G.append(("bytetrack", b, dict(track_high_thresh=hi, new_track_thresh=min(hi + 0.1, 0.9), match_thresh=m)))
    for hi, m, ub, b in itertools.product([0.25, 0.5], [0.8, 0.9], [False, True], [1, 3]):
        G.append(("ocsort", b, dict(track_high_thresh=hi, new_track_thresh=min(hi + 0.1, 0.9), match_thresh=m, use_byte=ub)))
    for hi, m, b in itertools.product([0.3, 0.5], [0.8, 0.9], [1, 3]):
        G.append(("deepocsort", b, dict(track_high_thresh=hi, new_track_thresh=min(hi + 0.1, 0.9), match_thresh=m)))
    for hi, m, b in itertools.product([0.25, 0.5], [0.8, 0.9], [1, 3]):
        G.append(("botsort", b, dict(track_high_thresh=hi, new_track_thresh=min(hi + 0.1, 0.9), match_thresh=m)))
    for hi, m, lm, b in itertools.product([0.5, 0.6], [0.6, 0.7, 0.8], [0.0, 0.9], [1, 3]):
        G.append(("tracktrack", b, dict(track_high_thresh=hi, match_thresh=m, lost_match_thr=lm)))
    for hi, m, b in itertools.product([0.25, 0.5], [0.8, 0.9], [1, 3]):
        G.append(("fasttrack", b, dict(track_high_thresh=hi, new_track_thresh=min(hi + 0.1, 0.9), match_thresh=m)))
    for hi, gate, vel, b, mh in itertools.product([0.3, 0.5], [8, 12], [0.0, 0.3], [1, 3], [1, 3]):
        G.append(("centroid", b, dict(assoc="centroid", conf_high=hi, conf_new=hi, gate_px=gate, vel_alpha=vel, min_hits=mh)))
    for hi, im, gm, b, mh in itertools.product([0.3, 0.5], [0.1, 0.3], [25, 40], [1, 3], [1, 3]):
        G.append(("centroid", b, dict(assoc="mask", conf_high=hi, conf_new=hi, iou_min=im, gate_max_px=gm, min_hits=mh)))
    return G


def run_name(tracker, b, sets):
    tag = "_".join(f"{k}{v}" for k, v in sorted(sets.items())).replace(".", "p")
    return f"{DET}__{tracker}_b{b:g}s__{tag}", tag


def track(cfg):
    tracker, b, sets = cfg
    name, tag = run_name(tracker, b, sets)
    if (a.work / SPAN / name / "tracks.csv.gz").exists():
        return name, 0, ""
    code, out = run([PY, "scripts/32_track.py", "--clip", "V1", "--tracker", tracker, "--buffer-s", f"{b:g}", "--tag", tag,
                     "--max-frames", str(a.max_frames), "--out-root", str(a.work), "--set"] + [f"{k}={v}" for k, v in sets.items()])
    return name, code, out[-500:]


# ---------------------------------------------------------------- stays + score
STITCH = {"U": [], "Gm": ["--relink-mode", "global", "--relink-gap-s", "2", "--relink-dist", "30", "--relink-overlap-s", "0.5",
                          "--relink-speed", "20"],
          "Gl": ["--relink-mode", "global", "--relink-gap-s", "5", "--relink-dist", "40", "--relink-overlap-s", "1", "--relink-speed", "20"]}


def stays_and_score(job):
    name, sid, sargs = job
    sc = SC / f"{name}__{sid}.json"
    if not sc.exists():
        code, out = run([PY, "scripts/33_stays.py", "--tracks", str(a.work / SPAN / name)] + sargs)
        line = [ln for ln in out.splitlines() if ln.startswith("Wrote ") or "exists (same settings)" in ln]
        if not line:
            return None, f"{name} {sid}: {out[-400:]}"
        csvp = line[-1].split("Wrote ")[-1] if line[-1].startswith("Wrote ") else line[-1].split("Stopped: ")[1].split(" exists")[0]
        csvp = Path(csvp) if Path(csvp).is_absolute() else ROOT / csvp
        code, out = run([PY, "scripts/36_eval_stays.py", "--clip", "V1", "--pred", str(csvp), "--boot", str(a.boot),
                         "--out", str(SC), "--name", sc.stem])
        if code:
            return None, f"{name} {sid}: {out[-400:]}"
    d = json.loads(sc.read_text())
    return dict(run=name, stays=sid, stay_args=" ".join(sargs), **{k: d.get(k) for k in KEYS}), ""


def table(rows, path):
    rows = sorted(rows, key=lambda r: (-(r["mostly_tracked_tiou50"] or 0), -(r["F1"] or 0)))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows); best:")
    for r in rows[:12]:
        print(f"  MT/tIoU {r['mostly_tracked_tiou50']:.2f}  MT {r['mostly_tracked']:.2f}  F1 {r['F1']:.2f}  AP {r['AP']:.2f}  "
              f"P {r['P']:.2f}  KMdiff {r['km_share_diff']:+.2f}  pred {r['n_pred']:5d}  {r['run'].split('__', 1)[1]}  [{r['stays']}]")
    return rows


def prev_top(stage, k):
    rows = list(csv.DictReader(open(OUTD / f"{stage}.csv")))
    return rows[:k]


with ThreadPoolExecutor(a.workers) as ex:
    if a.stage == "trackers":
        G = tracker_grid()
        print(f"{len(G)} tracking configs")
        done = list(ex.map(track, G))
        bad = [(n, o) for n, c, o in done if c]
        for n, o in bad:
            print("FAILED", n, o)
        jobs = [(n, sid, sa) for n, c, _ in done if not c for sid, sa in STITCH.items()]
    elif a.stage == "stitching":
        runs = []
        for r in prev_top("trackers", 10 * a.top):          # the best distinct tracking runs
            if r["run"] not in runs:
                runs.append(r["run"])
        runs = runs[:a.top]
        for spec in a.add_run:                              # e.g. the best combination of a random search
            tr, b, kv = spec.split(":", 2)
            sets = dict(x.split("=", 1) for x in kv.split(",") if x)
            sets = {k: (float(v) if v.replace(".", "", 1).isdigit() else v) for k, v in sets.items()}
            name, code, out = track((tr, float(b), sets))
            if code:
                sys.exit(f"tracking failed for {spec}: {out}")
            runs.append(name)
        # tight stitching (21.11.): loose distances (30-40 px) and links at the slit merged different bees on V1
        grid = itertools.product([1, 2.5, 5], [8, 12, 16, 20, 25], [0, 0.5, 1], [0], [0])
        jobs = []
        for g, d, o, v, hv in grid:
            sid = f"G_g{g}_d{d}_o{o}_v{v}_hv{hv}"
            sa = ["--relink-mode", "global", "--relink-gap-s", str(g), "--relink-dist", str(d), "--relink-overlap-s", str(o),
                  "--relink-speed", str(v), "--relink-hive", str(hv)]
            jobs += [(n, sid, sa) for n in runs]
    elif a.stage == "cuts":
        P = {"P1": ("bytetrack", 1.0, dict(track_high_thresh=0.6, new_track_thresh=0.7, match_thresh=0.7)),
             "P2": ("centroid", 1.0, dict(assoc="centroid", conf_high=0.3, conf_new=0.3, gate_px=8, min_hits=3, vel_alpha=0.0))}
        names = {}
        for k, cfg in P.items():
            name, code, out = track(cfg)
            if code:
                sys.exit(f"tracking failed for {k}: {out}")
            names[k] = name
        CUTJ = {"j0": [], "j6": ["--cut-jump", "6"], "j8": ["--cut-jump", "8"]}
        SLIT = {"s0": [], "sg": ["--cut-slit-gap", "2", "--cut-slit-band", "30"],
                "sa": ["--cut-slit-gap", "3", "--cut-slit-jump", "4", "--cut-slit-band", "40"]}
        ST = {"t1": ("1", "20", "0.5"), "t3": ("1", "12", "0.5"), "t5": ("1", "20", "0"), "t4": ("2", "16", "0.5")}
        jobs = []
        for (k, n), (j, ja), (sl, sa_), (t, (g, d, o)) in itertools.product(names.items(), CUTJ.items(), SLIT.items(), ST.items()):
            sa = ["--relink-mode", "global", "--relink-gap-s", g, "--relink-dist", d, "--relink-overlap-s", o, "--relink-speed", "0",
                  "--relink-hive", "0"] + ja + sa_
            jobs.append((n, f"{k}_{j}_{sl}_{t}", sa))
    else:
        top = prev_top("stitching", a.top)
        jobs = []
        for r in top:
            base = r["stay_args"].split()
            for fl, mn in itertools.product([0, 0.1, 0.25, 0.5, 1.0], [0, 0.2, 0.5, 1.0]):
                jobs.append((r["run"], f"{r['stays']}_f{fl}_min{mn}", base + ["--flicker-s", str(fl), "--min-s", str(mn)]))
    print(f"{len(jobs)} stay + score jobs")
    res = list(ex.map(stays_and_score, jobs))
    for _, err in res:
        if err:
            print("FAILED", err)
    rows = [r for r, _ in res if r]
    table(rows, OUTD / f"{a.stage}.csv")
