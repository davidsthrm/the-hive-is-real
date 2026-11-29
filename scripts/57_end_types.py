"""How stays end: end types per recording and, on the hand-clicked clips, pipeline vs. hand (descriptive, after the test).

Run:  .venv/bin/python scripts/57_end_types.py --final-test
Input:  reports/survival/<pipeline>__final/summary.json (names the frozen stays files of the whole recordings),
        those stays files, reports/test/<clip>__primary.json (names the frozen stays file and hand file of each clip),
        data/ground_truth/ (hand stays V1; test/ = T1, T3), config/roi.json (top edge of the board polygon)
Output: reports/tracking/end_types/summary.md + summary.json   (numbers only, safe for Git)

Why: "why are far more arrivals censored in 2125?" needs the end types, not only the censored share. The end type is a
fixed rule of scripts/33_stays.py (position at the entrance slit, neighbours, ROI line), not something the detector
learns, so it is checked here against the hand clicks. Nothing is fitted, selected or changed: the pipeline is frozen
(decision 98) and these numbers only describe it. T1 and T3 were already scored; this is a look after the test.

Definitions: arrivals = stays with an observed start (D4) longer than 0.25 s, as in the headline share; clip rows =
all stays starting in the scored window (predicted ones longer than 0.25 s, hand ones without the wasp flag), counted,
not matched bee by bee. The pipeline cuts a track into several stays far more often than the hand does, so compare
shares, not counts. "Open end" = into_crowd, lost or entered_hive (the track ends on the board).
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--final-test", action="store_true", help="required: reads test stay files (only after the one-time test)")
ap.add_argument("--out", default="reports/tracking/end_types", help="output folder")
a = ap.parse_args()
if not a.final_test:
    sys.exit("Stopped: reads test sequences and test stay files; run with --final-test (after the one-time test)")
from tuersteher import testgate  # noqa: E402

testgate.require("57_end_types.py", "descriptive: end types per recording and pipeline vs. hand on V1, T1, T3")

FPS, T0 = 59.94, 0.25
BEE = {2123: 40, 2125: 60}                      # bee length in px (config/roi.json: front = half a bee, 20 / 30 px)
HIVE_BAND = 25 / 40                             # 33_stays.py --hive-px 25 in 2123 pixels, scaled by bee length
UNSEEN_START = {"clip_start", "from_crowd", "image_border"}
OPEN = {"entered_hive", "into_crowd", "lost"}
SEEN_END = {"entered_hive", "left_board", "flew_off", "walked_off_front"}
roi = json.loads((ROOT / "config/roi.json").read_text())["recordings"]


def rows(path):
    with open(ROOT / path, newline="") as fh:
        return list(csv.DictReader(fh))


def dur(r):
    return (int(r["end_frame"]) - int(r["start_frame"]) + 1) / FPS


def below_edge(rec, r):
    """End point below the top edge of the board polygon, in bee lengths."""
    (x0, y0), (x1, y1) = roi[str(rec)]["polygon"][:2]
    x = float(r["end_x"])
    return (float(r["end_y"]) - (y0 + (y1 - y0) * (x - x0) / (x1 - x0))) / BEE[rec]


def shares(rs):
    c = Counter(r["end_type"] for r in rs)
    return {k: [v, v / len(rs)] for k, v in c.most_common()}


out = {"recordings": {}, "clips": {}}
surv = sorted((ROOT / "reports/survival").glob("*__final/summary.json"))
if len(surv) != 1:
    sys.exit(f"Stopped: expected one reports/survival/*__final/summary.json, found {len(surv)}")


def find_stays_files(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "stays_file":
                yield v
            else:
                yield from find_stays_files(v)
    elif isinstance(node, list):
        for v in node:
            yield from find_stays_files(v)


for f in find_stays_files(json.loads(surv[0].read_text())):
    rec = 2125 if "rec2125" in f else 2123
    R = rows(f)
    if rec == 2125:
        R = [r for r in R if int(r["start_frame"]) >= 600]          # camera set-up, split v1
    A = [r for r in R if r["start_type"] not in UNSEEN_START and dur(r) > T0]
    seen = sum(r["end_censored"] == "0" for r in A)
    o = [r for r in A if r["end_type"] in OPEN]
    d = np.array([below_edge(rec, r) for r in o])
    nb = np.array([float(r["end_neighbours"]) for r in o])
    out["recordings"][str(rec)] = dict(
        stays_file=f, arrivals=len(A), observed_ends=seen, censored_share=1 - seen / len(A), end_types=shares(A),
        open_ends=len(o), open_below_edge_median_bee_lengths=float(np.median(d)),
        open_in_hive_band_share=float((d <= HIVE_BAND + 1e-9).mean()), open_with_2_neighbours_share=float((nb >= 2).mean()))

for clip, window_s, rec in (("V1", 30, 2123), ("T1", 60, 2123), ("T3", 60, 2125)):
    info = json.loads((ROOT / f"reports/test/{clip}__primary.json").read_text())
    pred_f, hand_f = info["pred"], info["gt"]
    last = round(window_s * FPS)
    P = [r for r in rows(pred_f) if int(r["start_frame"]) < last and dur(r) > T0]
    H = [r for r in rows(hand_f) if int(r["start_frame"]) < last and r.get("status", "done") == "done"
         and "wasp" not in r.get("flags", "")]
    entry = dict(window_s=window_s, rec=rec)
    for name, rs in (("pipeline", P), ("hand", H)):
        c = Counter(r["end_type"] for r in rs)
        seen = sum(c[t] for t in SEEN_END)
        entry[name] = dict(stays=len(rs), end_types=shares(rs), entered_hive=c["entered_hive"],
                           entered_hive_share_of_stays=c["entered_hive"] / len(rs), observed_ends=seen,
                           entered_hive_share_of_observed_ends=c["entered_hive"] / seen if seen else None)
    d = np.array([below_edge(rec, r) for r in H if r["end_type"] == "entered_hive"])
    entry["hand_hive_ends_below_edge_median_bee_lengths"] = float(np.median(d))
    entry["hand_hive_ends_in_hive_band_share"] = float((d <= HIVE_BAND + 1e-9).mean())
    out["clips"][clip] = entry

O = ROOT / a.out
O.mkdir(parents=True, exist_ok=True)
(O / "summary.json").write_text(json.dumps(out, indent=1))
pc = lambda x: "–" if x is None else f"{100 * x:.0f} %"
L = ["# How stays end: pipeline end types (descriptive, after the one-time test)", "",
     "Generated by `scripts/57_end_types.py --final-test`. Nothing fitted or changed (pipeline frozen, decision 98). "
     "End types are fixed rules of `scripts/33_stays.py`. Counts are not matched bee by bee; compare shares.", "",
     "## Whole recordings: arrivals longer than 0.25 s", "",
     "| end type | " + " | ".join(out["recordings"]) + " |", "|---|" + "---|" * len(out["recordings"])]
types = ["entered_hive", "left_board", "into_crowd", "lost", "image_border", "clip_end"]
for t in types:
    L.append(f"| {t} | " + " | ".join(pc(v["end_types"].get(t, [0, 0])[1]) for v in out["recordings"].values()) + " |")
R_ = out["recordings"].values()
L += ["| **censored** | " + " | ".join(pc(v["censored_share"]) for v in R_) + " |",
      "| arrivals (observed ends) | " + " | ".join(f"{v['arrivals']} ({v['observed_ends']})" for v in R_) + " |",
      "| open ends: median distance below the top edge (bee lengths) | "
      + " | ".join(f"{v['open_below_edge_median_bee_lengths']:.2f}" for v in R_) + " |",
      "| open ends inside the hive band (≤ 0.63 bee lengths) | " + " | ".join(pc(v["open_in_hive_band_share"]) for v in R_) + " |",
      "| open ends with ≥ 2 neighbours | " + " | ".join(pc(v["open_with_2_neighbours_share"]) for v in R_) + " |", "",
      "## Hand-clicked clips: pipeline vs. hand, stays starting in the scored window", "",
      "| | " + " | ".join(f"{c} ({v['rec']}, {v['window_s']} s)" for c, v in out["clips"].items()) + " |",
      "|---|" + "---|" * len(out["clips"])]
C_ = out["clips"].values()
for label, key in (("stays", "stays"), ("into the hive (count)", "entered_hive"), ("observed ends (count)", "observed_ends")):
    L.append(f"| {label}: pipeline / hand | " + " | ".join(f"{v['pipeline'][key]} / {v['hand'][key]}" for v in C_) + " |")
for label, key in (("into the hive, share of all stays", "entered_hive_share_of_stays"),
                   ("into the hive, share of observed ends", "entered_hive_share_of_observed_ends")):
    L.append(f"| {label}: pipeline / hand | " + " | ".join(f"{pc(v['pipeline'][key])} / {pc(v['hand'][key])}" for v in C_) + " |")
L += ["| hand 'into the hive' ends: median distance below the top edge (bee lengths) | "
      + " | ".join(f"{v['hand_hive_ends_below_edge_median_bee_lengths']:.2f}" for v in C_) + " |",
      "| hand 'into the hive' ends inside the hive band | " + " | ".join(pc(v["hand_hive_ends_in_hive_band_share"]) for v in C_) + " |",
      ""]
(O / "summary.md").write_text("\n".join(L))
print("\n".join(L))
