"""Phase 4 step 3f: a learned link model for the stitching, trained on hand-clicked TRAIN tracks (decision 84).

Run:  .venv/bin/python scripts/36f_link_model.py --build     P1 tracks + stitching candidates of every clicked train window, labelled
      .venv/bin/python scripts/36f_link_model.py --train     logistic regression + leave-one-sequence-out check (train data only;
                                                             clicked windows + the yes/no answers of 36h_link_questions.py)
      .venv/bin/python scripts/36f_link_model.py --eval      P1 with the learned linking on V1 (val), several p_min
Input:  config/train_tracks_v1.json, data/ground_truth/stays_TRnn_*.csv (David's clicked train windows; bees present at the
        window start), data/tracks/rec2123_seqNNN-NNN/y26s_l12_n40_s0__bytetrack_b1s__P1/ (made here if missing)
Output: data/archive/identity/links/<clip>_candidates.csv (features + label)   derived from frames: data/, git-ignored
        data/archive/models/link/<run>/model.json                              weights, feature scaling, training summary
        reports/archive/tracking/linking/<name>.json + summary.md                V1 scores (numbers only)

How the labels come about: every stitching candidate (a piece of track A ends, a piece of track B starts within 2 s and
40 px, never across the slit) gets the identity of the clicked bee each piece follows (>= 60 % of its last / first 30
rows within 15 px of the lag-corrected clicked path); same clicked bee = 1, two different clicked bees = 0, otherwise
unknown (e.g. a newly arrived bee, which is not clicked) and left out. Features: src/tuersteher/linking.py.
Why a logistic regression: few hundred to few thousand labelled decisions, 13 interpretable features; the weights show what
the model relies on (lecture S.48), and it cannot memorise the way the triplet CNN did.
Adoption rule (decision 84): only if it beats P1 on V1 by more than one standard error (~0.04 mostly tracked) without
hurting the share error.
"""
import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tuersteher.linking import NAMES, LinkModel  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--build", action="store_true")
ap.add_argument("--train", action="store_true")
ap.add_argument("--eval", action="store_true")
ap.add_argument("--run", default="link_lr_v1", help="model name (default link_lr_v1)")
ap.add_argument("--p-min", type=float, nargs="*", default=[0.3, 0.5, 0.7])
a = ap.parse_args()

PY = str(ROOT / ".venv/bin/python")
ENV = {**os.environ, **{k: "1" for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TORCH_NUM_THREADS")}}
GATES = ["--relink-mode", "global", "--relink-gap-s", "2", "--relink-dist", "40", "--relink-overlap-s", "0.5", "--relink-speed", "0",
         "--relink-hive", "0"]
P1_TRACK = ["--tracker", "bytetrack", "--buffer-s", "1", "--set", "track_high_thresh=0.6", "new_track_thresh=0.7", "match_thresh=0.7",
            "--tag", "P1"]
LINKS = ROOT / "data/archive/identity/links"
MODEL = ROOT / "data/archive/models/link" / a.run
LAG, R_ON = 15, 15.0


def clicked_paths(csv_path, hi):
    """Clicked bees of a window: id -> (frames, x, y), playback waypoints shifted back by the hand's lag."""
    out = {}
    for r in csv.DictReader(open(csv_path)):
        if r.get("status", "done") == "open" or "wasp" in r["flags"]:
            continue
        s, e = int(r["start_frame"]), int(r["end_frame"])
        wps = sorted(tuple(int(v) for v in w.split(":")) for w in r["waypoints"].split(";") if w)
        fr_ = [w[0] for w in wps]
        play = [(k > 0 and fr_[k] - fr_[k - 1] == 10) or (k + 1 < len(fr_) and fr_[k + 1] - fr_[k] == 10) for k in range(len(fr_))]
        wps = sorted({(w[0] - LAG if pl else w[0]): (w[0] - LAG if pl else w[0], w[1], w[2]) for w, pl in zip(wps, play)
                      if s < (w[0] - LAG if pl else w[0]) < e}.values())
        P = [(s, float(r["start_x"]), float(r["start_y"]))] + wps + [(e, float(r["end_x"]), float(r["end_y"]))]
        fr = np.arange(s, min(e, hi) + 1)
        out[int(r["stay_id"])] = (fr, np.interp(fr, [p[0] for p in P], [p[1] for p in P]), np.interp(fr, [p[0] for p in P], [p[2] for p in P]))
    return out


def identity(rows, paths):
    """The clicked bee a piece follows (>= 60 % of its rows within R_ON px), or None."""
    votes = defaultdict(int)
    for f, x, y in rows:
        for bid, (fr, xs, ys) in paths.items():
            if fr[0] <= f <= fr[-1]:
                k = f - fr[0]
                if (xs[k] - x) ** 2 + (ys[k] - y) ** 2 <= R_ON ** 2:
                    votes[bid] += 1
    if not votes:
        return None
    bid, n = max(votes.items(), key=lambda kv: kv[1])
    return bid if n >= 0.6 * len(rows) else None


if a.build:
    LINKS.mkdir(parents=True, exist_ok=True)
    reg = json.loads((ROOT / "config/train_tracks_v1.json").read_text())
    for c in reg["clips"]:
        s = c["seqs"][0]
        gt = ROOT / f"data/ground_truth/stays_{c['id']}_rec2123_seq{s:03d}-{s:03d}.csv"
        if not gt.exists():
            continue
        tdir = ROOT / f"data/archive/tracks/rec2123_seq{s:03d}-{s:03d}/y26s_l12_n40_s0__bytetrack_b1s__P1"
        if not (tdir / "tracks.csv.gz").exists():
            subprocess.run([PY, "scripts/32_track.py", "--rec", "2123", "--seqs", str(s)] + P1_TRACK, cwd=ROOT, check=True, capture_output=True, env=ENV)
        cand = LINKS / f"{c['id']}_candidates_raw.csv"
        subprocess.run([PY, "scripts/33_stays.py", "--tracks", str(tdir)] + GATES + ["--dump-candidates", str(cand)], cwd=ROOT,
                       capture_output=True, env=ENV)
        hi = int(round(c["window_s"][1] * 59.94)) - 1
        paths = clicked_paths(gt, hi)
        T = defaultdict(list)
        with gzip.open(tdir / "tracks.csv.gz", "rt") as fh:
            for r in csv.DictReader(fh):
                f = int(r["frame"])
                if f <= hi + 60:
                    T[int(r["track_id"])].append((f, float(r["cx"]), float(r["cy"])))
        rows_out, n1, n0 = [], 0, 0
        for r in csv.DictReader(open(cand)):
            fe, fs = int(r["end_frame"]), int(r["start_frame"])
            if fe > hi or fs > hi:
                continue
            ea = [x for x in T[int(r["end_track"])] if x[0] <= fe][-30:]
            sb = [x for x in T[int(r["start_track"])] if x[0] >= fs][:30]
            ia, ib = identity(ea, paths), identity(sb, paths)
            if ia is None or ib is None:
                continue
            lab = int(ia == ib); n1 += lab; n0 += 1 - lab
            rows_out.append([c["id"]] + [r[k] for k in NAMES] + [lab])
        with open(LINKS / f"{c['id']}_candidates.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["clip"] + NAMES + ["label"]); w.writerows(rows_out)
        print(f"{c['id']} seq {s:03d}: {len(paths)} clicked bees, {n1} same-bee and {n0} different-bee candidates")

if a.train:
    X, y, g = [], [], []                                       # g = the train sequence (TR windows and 36h answers share them)
    seq_of = {c["id"]: c["seqs"][0] for c in json.loads((ROOT / "config/train_tracks_v1.json").read_text())["clips"]}
    for f in sorted(LINKS.glob("TR*_candidates.csv")) + sorted(LINKS.glob("AL_candidates.csv")):
        for r in csv.DictReader(open(f)):
            X.append([float(r[k]) for k in NAMES]); y.append(int(r["label"]))
            g.append(f"seq{seq_of[r['clip']]:03d}" if r["clip"] in seq_of else r["clip"].replace("AL_", ""))
    if not X:
        sys.exit("Stopped: no labelled candidates yet (click train windows and --build, or answer questions in 36h)")
    X, y, g = np.array(X), np.array(y), np.array(g)

    def auc(p, t):
        pos, neg = p[t == 1], p[t == 0]
        return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()) if len(pos) and len(neg) else float("nan")
    loo = {}
    for clip in sorted(set(g)):                                # leave one sequence out: an honest estimate on train data only
        tr, te = g != clip, g == clip
        if len(set(y[tr])) == 2 and len(set(y[te])) == 2:
            loo[clip] = auc(LinkModel.fit(X[tr], y[tr]).prob(X[te]), y[te])
    m = LinkModel.fit(X, y)
    MODEL.mkdir(parents=True, exist_ok=True)
    m.save(MODEL / "model.json", extra={"date": datetime.now().isoformat(timespec="seconds"), "n": int(len(y)), "positives": int(y.sum()),
                                        "clips": sorted(set(g)), "loo_auc": loo, "train_auc": auc(m.prob(X), y)})
    print(f"{len(y)} labelled candidates ({y.sum()} same bee) from {len(set(g))} train sequences; train AUC {auc(m.prob(X), y):.3f}; "
          f"leave-one-sequence-out AUC " + ", ".join(f"{k} {v:.2f}" for k, v in loo.items()))
    print("weights (standardised): " + ", ".join(f"{n} {w:+.2f}" for n, w in sorted(zip(NAMES, m.w), key=lambda t: -abs(t[1]))))

if a.eval:
    out = ROOT / "reports/archive/tracking/linking"; out.mkdir(parents=True, exist_ok=True)
    R = ROOT / "data/tracks/V1_rec2123_seq063-065/y26s_l12_n40_s0__bytetrack_b1s__P1"
    lines = ["| setting | mostly tracked | F1 [95 %] | precision | share error | predicted stays |", "|---|---|---|---|---|---|"]
    for pm in a.p_min:
        p = subprocess.run([PY, "scripts/33_stays.py", "--tracks", str(R)] + GATES + ["--relink-model", str(MODEL / "model.json"),
                            "--relink-p-min", str(pm)], cwd=ROOT, capture_output=True, text=True, env=ENV)
        line = [l for l in (p.stdout + p.stderr).splitlines() if l.startswith("Wrote") or "exists (same" in l]
        if not line:
            sys.exit(p.stdout[-500:] + p.stderr[-500:])
        csvp = line[-1].split("Wrote ")[-1] if line[-1].startswith("Wrote") else line[-1].split("Stopped: ")[1].split(" exists")[0]
        nm = f"V1_P1_{a.run}_p{pm:g}"
        subprocess.run([PY, "scripts/36_eval_stays.py", "--clip", "V1", "--pred", csvp, "--click-lag", "15", "--boot", "1000",
                        "--out", str(out), "--name", nm], cwd=ROOT, capture_output=True, env=ENV)
        d = json.loads((out / f"{nm}.json").read_text())
        lines.append(f"| P1 + {a.run}, p_min {pm:g} | {d['mostly_tracked_tiou50']:.3f} | {d['F1']:.2f} [{d['ci95']['F1'][0]:.2f}, "
                     f"{d['ci95']['F1'][1]:.2f}] | {d['P']:.2f} | {d['km_share_diff']:+.2f} | {d['n_pred']} |")
    (out / "summary.md").write_text(f"# Learned linking on V1 (val)\n\nP1 reference: mostly tracked 0.437, F1 0.76, share error -0.02 "
                                    f"(adopt only if > +0.04 without hurting the share; decision 84).\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
