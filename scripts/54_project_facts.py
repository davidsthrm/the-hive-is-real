"""Descriptive facts for the learning suite and the Q&A: how 2123 and 2125 differ, crowding vs. accuracy, hand-label effort, split leak.

Run:  .venv/bin/python scripts/54_project_facts.py --final-test
Out:  reports/dataset/facts/facts.json + facts.md (numbers only; no images)

Why: the Q&A asks "how do the two recordings differ (traffic, density)?", "does accuracy drop on crowded boards?",
"how much was labelled by hand?" and "do bees cross the split buffer?". All answers are descriptive: nothing here
is tuned, chosen or fed back into the frozen pipeline (decision 98). It reads the whole recordings (incl. test
sequences) and the test stay files' sizes, so it runs only after the one-time test, through the test gate.

Sources it reads (all existing, nothing re-run):
- detection cache data/detections/y26s_l12_n40_s0/ (detector v1, every frame; sampled every --every frames),
  confidence >= the frozen operating confidence, on board = mask centroid (cx, cy) inside ROI v1;
- frozen P1 stays of the whole recordings (data/tracks/rec2123_seq015-089, rec2125_seq000-020);
- Level-1 per-frame scores of val and test (reports/detector/yolo26/eval/...json, "frames");
- Level-3 results per clip (reports/test/<clip>__primary.json);
- labels v1.2 (data/labelling_v1.2/round1|2/*.json) and the split (splits/split_v1.json, frames list);
- stay ground truth CSV + meta (data/ground_truth/, incl. test/): number of bees, bee-seconds, clicking time.
Crowding measures (per bee, in bee lengths so 2123 and 2125 compare: 1 bee = 40 px in 2123, 60 px in 2125,
config/roi.json "front" = half a bee): neighbours within one bee length (>= 2 = the pipeline's crowd rule),
nearest-neighbour distance; per frame: bees on board, board coverage = summed mask area / ROI area.
"""
import argparse
import glob
import gzip
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--final-test", action="store_true", help="required: reads whole recordings incl. test sequences (after the test)")
ap.add_argument("--every", type=int, default=30, help="use every n-th frame of the detection cache (default 30 = 2 per s)")
ap.add_argument("--out", default="reports/dataset/facts", help="output folder")
a = ap.parse_args()
if not a.final_test:
    sys.exit("Stopped: reads test sequences and test stay files; run with --final-test (after the one-time test)")
from tuersteher import testgate  # noqa: E402

testgate.require("54_project_facts.py", "descriptive facts: recordings, crowding vs accuracy, label effort, split leak")
man = json.loads(testgate.MANIFEST.read_text())
CONF = man["detector"]["operating_conf"]
FPS, FPSEQ = 59.94005994005994, 1800
BEE = {2123: 40.0, 2125: 60.0}
roi = json.loads((ROOT / "config/roi.json").read_text())["recordings"]
POLY = {int(r): MPath(np.array(v["polygon"], float)) for r, v in roi.items()}


def poly_area(p):
    x, y = np.array(p, float).T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


ROI_AREA = {int(r): poly_area(v["polygon"]) for r, v in roi.items()}
DET = ROOT / "data/detections/y26s_l12_n40_s0"
out = ROOT / a.out
out.mkdir(parents=True, exist_ok=True)
F = {"date": datetime.now().isoformat(timespec="seconds"), "script": "scripts/54_project_facts.py",
     "operating_conf": CONF, "every_nth_frame": a.every, "bee_length_px": BEE}


def spearmanr(x, y, perms=5000, seed=0):
    """Spearman rho (Pearson on ranks) and a two-sided permutation p value (no scipy in the venv)."""
    x, y = pd.Series(x, dtype=float), pd.Series(y, dtype=float)
    ok = x.notna() & y.notna()
    rx, ry = x[ok].rank().to_numpy(), y[ok].rank().to_numpy()
    if len(rx) < 3 or rx.std() == 0 or ry.std() == 0:
        return type("R", (), {"statistic": float("nan"), "pvalue": float("nan")})
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(perms)])
    return type("R", (), {"statistic": rho, "pvalue": float((np.sum(np.abs(null) >= abs(rho)) + 1) / (perms + 1))})


def q(x, p):
    return float(np.percentile(x, p)) if len(x) else float("nan")


# ---------- A. frames from the detection cache ----------
def frame_rows(rec, seq, frames=None):
    rows = []
    with gzip.open(DET / f"rec{rec}_seq{seq:03d}.jsonl.gz", "rt") as fh:
        for i, line in enumerate(fh):
            if frames is None and i % a.every:
                continue
            if frames is not None and i not in frames:
                continue
            if rec == 2125 and seq == 0 and i < 600:      # camera set-up (config/roi.json)
                continue
            d = json.loads(line)
            dets = [x for x in d["dets"] if x[4] >= CONF]
            if not dets:
                rows.append((seq, d["f"], 0, np.nan, np.nan, np.nan, 0.0))
                continue
            c = np.array([[x[6], x[7]] for x in dets])
            area = np.array([x[8] for x in dets], float)
            on = POLY[rec].contains_points(c)
            c, area = c[on], area[on]
            n = len(c)
            if n == 0:
                rows.append((seq, d["f"], 0, np.nan, np.nan, np.nan, 0.0))
                continue
            dist = np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1)) / BEE[rec]
            np.fill_diagonal(dist, np.inf)
            nb = (dist <= 1.0).sum(1)
            nn = dist.min(1) if n > 1 else np.array([np.nan])
            rows.append((seq, d["f"], n, float(np.mean(nb >= 2)), float(np.nanmedian(nn)), float(np.median(area)),
                         float(area.sum() / ROI_AREA[rec])))
    return rows


COLS = ["seq", "f", "n_on_board", "crowd_share", "nn_median_bee", "area_median_px", "coverage"]
seqs = {2123: range(15, 90), 2125: range(0, 21)}
fr = {}
for rec, ss in seqs.items():
    rows = []
    for s in ss:
        rows += frame_rows(rec, s)
    fr[rec] = pd.DataFrame(rows, columns=COLS)
    print(f"rec {rec}: {len(rows)} sampled frames")

split = json.loads((ROOT / "splits/split_v1.json").read_text())
role_of = {}
for role, ss in split["blocks_rec2123"].items():
    for s in ss:
        role_of[s] = role
light = {}
fl = pd.read_csv(ROOT / "reports/dataset/split/frames_v1.csv")
for _, r in fl.iterrows():
    light[(int(r.rec), int(r.seq))] = r.phase

rec_facts = {}
for rec, d in fr.items():
    n = d.n_on_board
    rec_facts[rec] = {
        "minutes": round(len(d) * a.every / FPS / 60, 2),
        "sampled_frames": int(len(d)),
        "bees_on_board_median": float(n.median()), "bees_on_board_p10": q(n, 10), "bees_on_board_p90": q(n, 90),
        "bees_on_board_max": int(n.max()),
        "mask_area_median_px": float(d.area_median_px.median()),
        "bee_length_from_area_ratio_vs_2123": None,
        "roi_area_px": ROI_AREA[rec],
        "board_coverage_median": float(d.coverage.median()), "board_coverage_p90": q(d.coverage, 90),
        "share_of_bees_in_crowd_rule_median": float(d.crowd_share.median()),
        "nearest_neighbour_median_bee_lengths": float(d.nn_median_bee.median()),
    }
rec_facts[2125]["bee_length_from_area_ratio_vs_2123"] = float(np.sqrt(rec_facts[2125]["mask_area_median_px"] / rec_facts[2123]["mask_area_median_px"]))
# 2123 by light phase (phase of the sequence's labelled frames)
by_light = {}
d = fr[2123].copy()
d["light"] = [light.get((2123, s), "no labelled frame") for s in d.seq]
for lp, g in d.groupby("light"):
    by_light[lp] = {"sampled_frames": int(len(g)), "bees_on_board_median": float(g.n_on_board.median()),
                    "board_coverage_median": float(g.coverage.median()), "crowd_share_median": float(g.crowd_share.median())}
rec_facts[2123]["by_light"] = by_light


# ---------- B. traffic from the frozen P1 stays ----------
def stays_file(span):
    fs = glob.glob(str(ROOT / f"data/tracks/{span}/*__P1/stays__*.csv"))
    return pd.read_csv(fs[0]), fs[0]


for rec, span in {2123: "rec2123_seq015-089", 2125: "rec2125_seq000-020"}.items():
    st, f = stays_file(span)
    mins = rec_facts[rec]["minutes"]
    arr = st[(st.start_censored == 0) & (st.duration_s > 0.25)]
    rec_facts[rec]["traffic"] = {
        "stays_file": str(Path(f).relative_to(ROOT)),
        "predicted_stays_per_min": round(len(st) / mins, 1),
        "arrivals_gt_0.25s_per_min": round(len(arr) / mins, 1),
        "into_hive_per_min (end_type entered_hive)": round(float((st.end_type == "entered_hive").sum()) / mins, 1),
        "out_of_hive_per_min (start_type from_hive)": round(float((st.start_type == "from_hive").sum()) / mins, 1),
        "start_types": st.start_type.value_counts().to_dict(),
        "end_types_of_arrivals": arr.end_type.value_counts().to_dict(),
        "arrivals_end_censored_share": round(float(arr.end_censored.mean()), 3),
        "note": "predicted, fragment-inflated (broken tracks start new stays): a relative measure, not a bee count",
    }
    # Little's law check: mean bees on board = arrival rate x mean stay
    rec_facts[rec]["traffic"]["mean_bees_on_board"] = round(float(fr[rec].n_on_board.mean()), 1)
F["recordings"] = rec_facts

# ---------- C. labels ----------
lab = []
for rnd in (1, 2):
    for f in sorted(glob.glob(str(ROOT / f"data/labelling_v1.2/round{rnd}/*.json"))):
        j = json.loads(Path(f).read_text())
        name = Path(f).stem
        rec, seq = int(name[3:7]), int(name.split("_seq")[1][:3])
        sh = j["shapes"]
        bees = [s for s in sh if s["label"] == "bee"]
        crowds = [s for s in sh if s["label"] == "bee_crowd"]
        role = "test" if rec == 2125 else role_of.get(seq, "?")
        lab.append({"file": name + ".png", "rec": rec, "seq": seq, "round": rnd, "role": role,
                    "bees": len(bees), "flying": sum(bool(s.get("flags", {}).get("flying")) for s in bees),
                    "unsure": sum(bool(s.get("flags", {}).get("unsure")) for s in bees),
                    "crowd_regions": len(crowds),
                    "crowd_area_px": float(sum(poly_area(s["points"]) for s in crowds)) if crowds else 0.0})
lab = pd.DataFrame(lab)
F["labels"] = {
    "frames": int(len(lab)), "bees": int(lab.bees.sum()), "crowd_regions": int(lab.crowd_regions.sum()),
    "flying_flagged": int(lab.flying.sum()), "unsure_flagged": int(lab.unsure.sum()),
    "by_role": {r: {"frames": int(len(g)), "bees": int(g.bees.sum()), "bees_per_frame_median": float(g.bees.median()),
                    "crowd_regions": int(g.crowd_regions.sum())} for r, g in lab.groupby("role")},
    "by_rec": {int(r): {"frames": int(len(g)), "bees": int(g.bees.sum()), "bees_per_frame_median": float(g.bees.median()),
                        "crowd_regions_per_frame_mean": round(float(g.crowd_regions.mean()), 2)} for r, g in lab.groupby("rec")},
    "by_round": {int(r): {"frames": int(len(g)), "bees": int(g.bees.sum())} for r, g in lab.groupby("round")},
}

# ---------- D. Level 1: crowding vs accuracy per frame ----------
L1 = {"val": "reports/detector/yolo26/eval/learning_curve/y26s_l12_n40_s0_val.json",
      "test": "reports/detector/yolo26/eval/final_test/y26s_l12_n40_s0_test.json"}
pf = []
for split_name, p in L1.items():
    for r in json.loads((ROOT / p).read_text())["frames"]:
        right, fa, sb = r["right"], r["false_alarms"], r["scored_bees"]
        miss = sb - right
        pf.append({"split": split_name, "file": r["file"], "rec": int(r["file"][3:7]), "scored_bees": sb, "right": right,
                   "false_alarms": fa, "missed": miss, "f1": 2 * right / (2 * right + fa + miss) if sb or fa else np.nan})
pf = pd.DataFrame(pf).merge(lab[["file", "crowd_regions", "crowd_area_px"]], on="file", how="left")
l1 = {}
for (sp, rec), g in pf.groupby(["split", "rec"]):
    rho_b = spearmanr(g.scored_bees, g.f1)
    rho_c = spearmanr(g.crowd_area_px, g.f1)
    l1[f"{sp} {rec}"] = {"frames": int(len(g)), "f1_median": round(float(g.f1.median()), 3),
                         "f1_min": round(float(g.f1.min()), 3),
                         "spearman_bees_vs_f1": [round(float(rho_b.statistic), 2), round(float(rho_b.pvalue), 3)],
                         "spearman_crowd_area_vs_f1": [round(float(rho_c.statistic), 2), round(float(rho_c.pvalue), 3)]}
allf = pf[pf.rec == 2123]
rho = spearmanr(allf.scored_bees, allf.f1)
med = allf.scored_bees.median()
l1["2123 val+test pooled"] = {"frames": int(len(allf)), "spearman_bees_vs_f1": [round(float(rho.statistic), 2), round(float(rho.pvalue), 3)],
                              "f1_median_below_median_bees": round(float(allf[allf.scored_bees <= med].f1.median()), 3),
                              "f1_median_above_median_bees": round(float(allf[allf.scored_bees > med].f1.median()), 3),
                              "median_bees": float(med)}
F["level1_crowding"] = l1
pf.to_csv(out / "level1_per_frame.csv", index=False)

# ---------- E. Level 3: crowding of each scored clip vs. its result ----------
clips = {"V1": (2123, [63], 30), "T1": (2123, [70, 71], 60), "T3": (2125, [7, 8], 60)}
l3 = {}
for c, (rec, ss, secs) in clips.items():
    rows = []
    for s in ss:
        rows += frame_rows(rec, s)
    d = pd.DataFrame(rows, columns=COLS)
    j = json.loads((ROOT / f"reports/test/{c}__primary.json").read_text())
    l3[c] = {"bees_on_board_median": float(d.n_on_board.median()), "board_coverage_median": round(float(d.coverage.median()), 3),
             "crowd_share_median": round(float(d.crowd_share.median()), 3),
             "gt_stays": j["n_gt"], "gt_stays_per_min": round(j["n_gt"] / (secs / 60), 1),
             "gt_start_censored_share": round(j["gt_start_censored"] / j["n_gt"], 2),
             "mostly_tracked": round(j["mostly_tracked_tiou50"], 3), "lingering_F1": round(j["F1"], 3),
             "share_error": round(j["km_known_diff"], 3), "share_true": round(j["km_known_true"], 3),
             "start_abs_err_median_s": round(j["start_abs_err_median"], 2), "end_abs_err_median_s": round(j["end_abs_err_median"], 2)}
F["level3_crowding"] = l3

# ---------- F. hand-labelling effort (stay ground truth) ----------
eff = {}
for f in sorted(glob.glob(str(ROOT / "data/ground_truth/**/stays_*.csv"), recursive=True)):
    name = Path(f).name
    if "V1b" in name or "archive" in f:      # V1b: David's blind pass still running; archive: trial clicks
        continue
    g = pd.read_csv(f)
    done = g[g.status == "done"]
    meta = json.loads(Path(f.replace(".csv", ".meta.json")).read_text())
    act = sum(s.get("active_s", 0) for s in meta.get("sessions", []))
    eff[name.split("_rec")[0].replace("stays_", "")] = {
        "bees_done": int(len(done)), "bee_minutes": round(float(done.duration_s.sum()) / 60, 1),
        "waypoints": int(done.waypoints.fillna("").map(lambda w: len([x for x in w.split(";") if x])).sum()),
        "clicking_minutes": round(act / 60, 1), "clip_seconds": round((meta["window_frames"][1] - meta["window_frames"][0] + 1) / FPS, 1)}
tot = {"bees_done": sum(v["bees_done"] for v in eff.values()), "bee_minutes": round(sum(v["bee_minutes"] for v in eff.values()), 1),
       "clicking_minutes": round(sum(v["clicking_minutes"] for v in eff.values()), 1),
       "waypoints": sum(v["waypoints"] for v in eff.values())}
F["stay_ground_truth"] = {"per_clip": eff, "total": tot,
                          "note": "active clicking time from the clicker's meta (sessions active_s); V1b excluded (running)"}

# ---------- G. split leak: predicted stays that run across a buffer into a labelled val/test frame ----------
st, _ = stays_file("rec2123_seq015-089")
leak = []
for _, r in fl[(fl.rec == 2123) & (fl.split.isin(["val", "test"]))].iterrows():
    g = (int(r.seq) - 15) * FPSEQ + int(r.frame)
    on = st[(st.start_frame <= g) & (st.end_frame >= g)]
    src = [role_of.get(int(sf // FPSEQ) + 15, "?") for sf in on.start_frame]
    other = sum(1 for s in src if s not in (r.split, "buffer"))
    leak.append({"frame": r.file, "split": r.split, "on_board_stays": int(len(on)), "started_in_other_split": int(other),
                 "started_in_buffer": int(sum(1 for s in src if s == "buffer")),
                 "age_s_max": round(float(((g - on.start_frame) / FPS).max()), 1) if len(on) else 0.0})
leak = pd.DataFrame(leak)
F["split_leak"] = {"labelled_frames": int(len(leak)), "on_board_stays": int(leak.on_board_stays.sum()),
                   "started_in_other_split": int(leak.started_in_other_split.sum()),
                   "started_in_buffer": int(leak.started_in_buffer.sum()),
                   "share_other_split": round(float(leak.started_in_other_split.sum() / max(1, leak.on_board_stays.sum())), 4),
                   "note": "predicted stays are fragmented (too short), so this is a lower bound of bees seen in two splits"}
leak.to_csv(out / "split_leak_per_frame.csv", index=False)

(out / "facts.json").write_text(json.dumps(F, indent=1, default=float))

# ---------- report ----------
r3, r5 = rec_facts[2123], rec_facts[2125]
md = [f"# Project facts (descriptive, after the one-time test)\n",
      f"`scripts/54_project_facts.py --final-test`, {datetime.now():%d.%m.%Y}. Descriptive only: nothing here is tuned or fed back "
      f"(decision 98). Detector v1 cache, confidence ≥ {CONF:.3f} (frozen operating point), on board = mask centroid in ROI v1, "
      f"every {a.every}th frame. Crowding in bee lengths (1 bee = 40 px in 2123, 60 px in 2125).\n",
      "## 1. How 2123 and 2125 differ\n",
      "| | 2123 | 2125 |", "|---|---|---|",
      f"| video (min, sampled) | {r3['minutes']} | {r5['minutes']} |",
      f"| bees on the board per frame, median [p10, p90] | {r3['bees_on_board_median']:.0f} [{r3['bees_on_board_p10']:.0f}, {r3['bees_on_board_p90']:.0f}] | {r5['bees_on_board_median']:.0f} [{r5['bees_on_board_p10']:.0f}, {r5['bees_on_board_p90']:.0f}] |",
      f"| board covered by bee masks, median (p90) | {r3['board_coverage_median']:.2f} ({r3['board_coverage_p90']:.2f}) | {r5['board_coverage_median']:.2f} ({r5['board_coverage_p90']:.2f}) |",
      f"| bees with ≥ 2 neighbours within one bee length (crowd rule), median share | {r3['share_of_bees_in_crowd_rule_median']:.2f} | {r5['share_of_bees_in_crowd_rule_median']:.2f} |",
      f"| nearest neighbour, median (bee lengths) | {r3['nearest_neighbour_median_bee_lengths']:.2f} | {r5['nearest_neighbour_median_bee_lengths']:.2f} |",
      f"| mask area, median (px) | {r3['mask_area_median_px']:.0f} | {r5['mask_area_median_px']:.0f} (length ratio {r5['bee_length_from_area_ratio_vs_2123']:.2f}) |",
      f"| predicted arrivals > 0.25 s per min | {r3['traffic']['arrivals_gt_0.25s_per_min']} | {r5['traffic']['arrivals_gt_0.25s_per_min']} |",
      f"| predicted 'into the hive' per min | {r3['traffic']['into_hive_per_min (end_type entered_hive)']} | {r5['traffic']['into_hive_per_min (end_type entered_hive)']} |",
      f"| predicted 'out of the hive' per min | {r3['traffic']['out_of_hive_per_min (start_type from_hive)']} | {r5['traffic']['out_of_hive_per_min (start_type from_hive)']} |",
      f"| arrivals whose end is censored | {r3['traffic']['arrivals_end_censored_share']:.2f} | {r5['traffic']['arrivals_end_censored_share']:.2f} |",
      f"| labelled bees per frame, median | {F['labels']['by_rec'][2123]['bees_per_frame_median']:.0f} | {F['labels']['by_rec'][2125]['bees_per_frame_median']:.0f} |",
      f"| crowd regions per labelled frame, mean | {F['labels']['by_rec'][2123]['crowd_regions_per_frame_mean']} | {F['labels']['by_rec'][2125]['crowd_regions_per_frame_mean']} |",
      "\nTraffic numbers are predicted and fragment-inflated (a broken track starts a new stay): compare them between recordings only as a trend.",
      "\n2123 by light phase: " + "; ".join(f"{k}: {v['bees_on_board_median']:.0f} bees, coverage {v['board_coverage_median']:.2f}, crowd share {v['crowd_share_median']:.2f}" for k, v in by_light.items()),
      "\n## 2. Crowding vs. accuracy\n", "**Level 1 (per labelled frame, F1 at the frozen operating point; Spearman ρ, p):**\n",
      "| frames | n | F1 median | F1 min | ρ bees vs F1 | ρ crowd area vs F1 |", "|---|---|---|---|---|---|"]
for k, v in l1.items():
    if "pooled" in k:
        continue
    md.append(f"| {k} | {v['frames']} | {v['f1_median']} | {v['f1_min']} | {v['spearman_bees_vs_f1'][0]} ({v['spearman_bees_vs_f1'][1]}) | {v['spearman_crowd_area_vs_f1'][0]} ({v['spearman_crowd_area_vs_f1'][1]}) |")
pl = l1["2123 val+test pooled"]
md += [f"\n2123 val + test pooled ({pl['frames']} frames): ρ {pl['spearman_bees_vs_f1'][0]} (p {pl['spearman_bees_vs_f1'][1]}); F1 median {pl['f1_median_below_median_bees']} in frames with ≤ {pl['median_bees']:.0f} bees vs {pl['f1_median_above_median_bees']} above.\n",
       "**Level 3 (per scored clip):**\n", "| clip | bees on board | coverage | crowd share | hand stays / min | starts unknown | mostly tracked | lingering F1 | share error | start / end error (s) |",
       "|---|---|---|---|---|---|---|---|---|---|"]
for c, v in l3.items():
    md.append(f"| {c} | {v['bees_on_board_median']:.0f} | {v['board_coverage_median']} | {v['crowd_share_median']} | {v['gt_stays_per_min']} | {v['gt_start_censored_share']} | {v['mostly_tracked']} | {v['lingering_F1']} | {v['share_error']:+.2f} | {v['start_abs_err_median_s']} / {v['end_abs_err_median_s']} |")
md += ["\nThree clips are three points: a pattern, not a correlation. Within V1, the per-bee picture is in `docs/results/tracking_failures.md` (mostly tracked 0.62 / 0.38 / 0.17 for bees occluded < 5 % / 5–25 % / ≥ 25 % of their frames).\n",
       "## 3. Hand labels\n",
       f"Masks: {F['labels']['frames']} frames, {F['labels']['bees']} bees, {F['labels']['crowd_regions']} crowd regions, {F['labels']['flying_flagged']} bees flagged flying, {F['labels']['unsure_flagged']} unsure. "
       + "; ".join(f"{r}: {v['frames']} frames, {v['bees']} bees" for r, v in F["labels"]["by_role"].items()) + ".\n",
       "| stay clip | bees followed | bee-minutes | waypoints | clicking minutes | clip seconds |", "|---|---|---|---|---|---|"]
for c, v in eff.items():
    md.append(f"| {c} | {v['bees_done']} | {v['bee_minutes']} | {v['waypoints']} | {v['clicking_minutes']} | {v['clip_seconds']} |")
md.append(f"| **total** | {tot['bees_done']} | {tot['bee_minutes']} | {tot['waypoints']} | {tot['clicking_minutes']} | |")
sl = F["split_leak"]
md += ["\n## 4. Split leak (bees seen in two splits)\n",
       f"At the {sl['labelled_frames']} labelled val/test frames of 2123, {sl['on_board_stays']} predicted stays are on the board; "
       f"{sl['started_in_other_split']} of them ({sl['share_other_split']:.1%}) started in a block of another split, {sl['started_in_buffer']} in the buffer sequence. "
       "Predicted stays are fragmented, so this is a lower bound.\n"]
(out / "facts.md").write_text("\n".join(md))
print("\n".join(md))
