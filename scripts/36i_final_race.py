"""Phase 4 step 3i: the final tracker race on V1 (val), decided by the rule fixed beforehand in decision 92.

Run:  .venv/bin/python scripts/36i_final_race.py            stays + scores of every candidate, paired comparison with P1
Input:  track folders under data/tracks/V1_rec2123_seq063-065/ (made by 32_track.py; see CANDIDATES), the V1 stay GT
Output: reports/tracking/final_race/race.csv, race.json, summary.md   numbers only (scores, paired differences, the verdict)
        reports/tracking/final_race/boot/<name>.json                  per-draw bootstrap values (paired block bootstrap)

How the comparison is paired: 36_eval_stays.py --paired-block-s 3 resamples 3-second time blocks of the 30-s window
(every clicked stay and every unmatched prediction belongs to the block of its middle frame; by its start, the
89 bees present in frame 0 would all fall into one block), with the same seed for every
candidate; so draw k of P1 and draw k of a candidate score the same stretch of video, and the per-draw difference is a
paired difference. Blocks instead of single stays, because neighbouring stays share crowds and errors.

Rerun with the stay typing of decision 115 (30.11., val only; nothing chosen from it unless David decides):
      .venv/bin/python scripts/36i_final_race.py --tau 4.5 --stay-args="--frag-gap-s 1 --frag-dist 40 --hive-px 60 --front-px 40" \
          --share-key km_known_diff --with-raw --out-name final_race_C3
  --stay-args is appended to every candidate's 33_stays.py call; --share-key km_known_diff = the headline share (arrivals
  > 0.25 s) instead of all stays; --with-raw adds the off-the-shelf trackers of the search (BoT-SORT, OC-SORT, TrackTrack,
  ByteTrack with default settings), each with P1's tight stitching, so the tracker choice is checked on the same typing.
Rule (decision 92): (1) lingering F1 at tau 12 s decides if a candidate beats P1 beyond the paired 95 % interval;
(2) on a tie the smaller absolute share error (Kaplan-Meier, all stays) wins beyond its paired interval; (3) on a tie
the simpler pipeline wins: P1.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--block-s", type=float, default=3.0)
ap.add_argument("--tau", type=float, default=12.0)
ap.add_argument("--stay-args", default="", help="extra 33_stays.py arguments for every candidate (e.g. the typing of decision 115)")
ap.add_argument("--share-key", default="km_share_diff", choices=["km_share_diff", "km_known_diff"],
                help="share error for rule step 2: all stays (decision 92) or the headline share of arrivals > 0.25 s")
ap.add_argument("--with-raw", action="store_true", help="add BoT-SORT, OC-SORT, TrackTrack, default ByteTrack (each + tight stitching)")
ap.add_argument("--out-name", default="final_race", help="output folder under reports/tracking/ (default final_race)")
a = ap.parse_args()

PY = str(ROOT / ".venv/bin/python")
ENV = {**os.environ, **{k: "1" for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TORCH_NUM_THREADS")}}
V1 = "data/tracks/V1_rec2123_seq063-065/"
TIGHT = ["--relink-mode", "global", "--relink-gap-s", "1", "--relink-dist", "20", "--relink-overlap-s", "0", "--relink-hive", "0"]
NONE = ["--relink-mode", "global", "--relink-gap-s", "0"]
CANDIDATES = [   # name, label, tracks, stay args, what it adds
    ("P1", "P1: ByteTrack + tight stitching", "y26s_l12_n40_s0__bytetrack_b1s__P1", TIGHT, "reference (decision 83)"),
    ("P1_link", "P1 + learned link model", "y26s_l12_n40_s0__bytetrack_b1s__P1",
     TIGHT + ["--relink-model", "data/archive/models/link/link_lr_v3/model.json", "--relink-p-min", "0.3"],
     "stitching costs from a logistic regression on 1,079 links labelled from 255 hand-followed train bees + ~300 answers"),
    ("P1_id_s0", "P1 + bee identity (seed 0)", "y26s_l12_n40_s0__bytetrack_b1s__P1",
     TIGHT + ["--relink-embed", "data/archive/models/identity/emb64_tri_gt_tr123_s0_e12", "--relink-embed-w", "1"],
     "appearance distance from an identity network trained on clean pairs of 255 hand-followed train bees"),
    ("P1_id_s1", "P1 + bee identity (seed 1)", "y26s_l12_n40_s0__bytetrack_b1s__P1",
     TIGHT + ["--relink-embed", "data/archive/models/identity/emb64_tri_gt_tr123_s1_e12", "--relink-embed-w", "1"],
     "the same network, second seed (seed spread, S.44)"),
    ("P2", "own centroid tracker + stitching", "y26s_l12_n40_s0__centroid_b1s__P2",
     ["--relink-mode", "global", "--relink-gap-s", "1", "--relink-dist", "20", "--relink-overlap-s", "1", "--relink-hive", "0"],
     "mask-centroid matching instead of boxes (best raw tracker of the search)"),
    ("cot_point", "CoTracker3, point owns identity", "y26s_l12_n40_s0__cotracker_b1s__cotpt_g10", NONE,
     "a colleague's scheme: CoTracker3 point per bee, re-anchored on a detection every 16 frames"),
    ("cot_match", "CoTracker3 as motion model", "y26s_l12_n40_s0__cotracker_b1s__cot_g10_l10_lo0.6", NONE,
     "CoTracker3 predicts each bee's motion, detections matched every frame"),
]
if a.with_raw:
    CANDIDATES += [(f"raw_{t}", f"{lab} (settings of the search) + tight stitching", f"y26s_l12_n40_s0__{t}_b1s", TIGHT, "tracker check")
                   for t, lab in (("bytetrack", "ByteTrack default"), ("botsort", "BoT-SORT"), ("ocsort", "OC-SORT"),
                                  ("tracktrack", "TrackTrack"))]
EXTRA = a.stay_args.split()
SK = a.share_key
OUT = ROOT / "reports/tracking" / a.out_name
(OUT / "boot").mkdir(parents=True, exist_ok=True)


def stays(tracks, args):
    p = subprocess.run([PY, "scripts/33_stays.py", "--tracks", V1 + tracks, "--bee-scale"] + args + EXTRA, cwd=ROOT, capture_output=True,
                       text=True, env=ENV)
    lines = [l for l in (p.stdout + p.stderr).splitlines() if l.startswith("Wrote ") or "exists (same" in l]
    if not lines:
        sys.exit(f"33_stays.py failed for {tracks}:\n{(p.stdout + p.stderr)[-600:]}")
    l = lines[-1]
    return l.split("Wrote ")[-1] if l.startswith("Wrote ") else l.split("Stopped: ")[1].split(" exists")[0]


res, boot = {}, {}
for name, label, tracks, args, what in CANDIDATES:
    csvp = stays(tracks, args)
    subprocess.run([PY, "scripts/36_eval_stays.py", "--clip", "V1", "--pred", csvp, "--click-lag", "15", "--boot", str(a.boot), "--seed", "0",
                    "--tau", str(a.tau), "--pred-min-s", "0.25", "--paired-block-s", str(a.block_s), "--save-boot", str(OUT / "boot" / f"{name}.json"),
                    "--out", str(OUT), "--name", name], cwd=ROOT, capture_output=True, env=ENV, check=True)
    res[name] = json.loads((OUT / f"{name}.json").read_text()) | {"label": label, "stays_file": csvp, "adds": what}
    boot[name] = json.loads((OUT / "boot" / f"{name}.json").read_text())
    print(f"{name}: F1 {res[name]['F1']:.3f}, share error {res[name][SK]:+.3f}", flush=True)

ci = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]   # noqa: E731
ref = boot["P1"]
rows, verdicts = [], {}
for name, label, *_ in CANDIDATES:
    d, b = res[name], boot[name]
    dF1 = np.array(b["F1"]) - np.array(ref["F1"])
    dSh = np.abs(b[SK]) - np.abs(np.array(ref[SK]))       # < 0: closer to the true share than P1
    row = dict(name=name, label=label, F1=d["F1"], F1_ci=d["ci95"]["F1"], P=d["P"], R=d["R"], share_err=d[SK],
               share_err_ci=d["ci95"].get(SK), mostly_tracked=d["mostly_tracked_tiou50"], n_pred=d["n_pred"],
               dF1=d["F1"] - res["P1"]["F1"], dF1_ci=ci(dF1), dAbsShare=abs(d[SK]) - abs(res["P1"][SK]),
               dAbsShare_ci=ci(dSh), adds=d["adds"])
    if name != "P1":
        if row["dF1_ci"][0] > 0:
            v = "beats P1 on lingering F1"
        elif row["dF1_ci"][1] < 0:
            v = "worse than P1 on lingering F1"
        elif row["dAbsShare_ci"][1] < 0:
            v = "F1 tie, smaller share error than P1"
        elif row["dAbsShare_ci"][0] > 0:
            v = "F1 tie, larger share error than P1"
        else:
            v = "tie on F1 and share: the simpler P1 wins"
        row["verdict"] = verdicts[name] = v
    rows.append(row)

winners = [n for n, v in verdicts.items() if v.startswith("beats")]
if not winners:
    winners = [n for n, v in verdicts.items() if v.startswith("F1 tie, smaller")]
winner = max(winners, key=lambda n: res[n]["F1"]) if winners else "P1"
(OUT / "race.json").write_text(json.dumps({"rule": "decision 92", "tau": a.tau, "block_s": a.block_s, "boot": a.boot, "rows": rows,
                                           "winner": winner}, indent=1))
with open(OUT / "race.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=[k for k in rows[0] if k not in ("adds",)] + ["verdict"], extrasaction="ignore")
    w.writeheader(); w.writerows(rows)
L = ["# Final tracker race on V1 (val)", "",
     f"Rule fixed beforehand (decision 92). Lingering F1 at τ {a.tau:g} s, stays ≥ 0.25 s, click lag 15, bee scale; paired block bootstrap "
     f"({a.block_s:g}-s blocks, {a.boot} draws, seed 0): each difference compares the candidate with P1 on the same resampled video. "
     f"Share error = {SK}" + (f"; extra stay arguments: `{a.stay_args}`" if a.stay_args else "") + ".", "",
     "| candidate | lingering F1 [95 %] | Δ F1 vs P1 [paired 95 %] | share error | Δ abs. share error vs P1 [paired 95 %] | mostly tracked | verdict |",
     "|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['label']} | {r['F1']:.2f} [{r['F1_ci'][0]:.2f}, {r['F1_ci'][1]:.2f}] | "
             + ("–" if r["name"] == "P1" else f"{r['dF1']:+.3f} [{r['dF1_ci'][0]:+.3f}, {r['dF1_ci'][1]:+.3f}]") + f" | {r['share_err']:+.3f} | "
             + ("–" if r["name"] == "P1" else f"{r['dAbsShare']:+.3f} [{r['dAbsShare_ci'][0]:+.3f}, {r['dAbsShare_ci'][1]:+.3f}]")
             + f" | {r['mostly_tracked']:.3f} | {r.get('verdict', 'reference')} |")
L += ["", f"**Winner: {dict((r['name'], r['label']) for r in rows)[winner]}**", ""]
(OUT / "summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
