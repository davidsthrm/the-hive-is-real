"""Phase 4 step 3: Level-3 scorer - predicted stays against the hand-clicked stay ground truth of a val GT clip.

Run:  .venv/bin/python scripts/36_eval_stays.py --self-test                  synthetic stays with known answers
      .venv/bin/python scripts/36_eval_stays.py --clip V1 --pred data/tracks/V1_rec2123_seq063-065/<run>/stays__<tag>.csv
      .venv/bin/python scripts/36_eval_stays.py --clip V1 --pred <csv> --tau 20 --d5 ended
Input:  data/ground_truth/stays_<clip name>.csv (+ .meta.json) from scripts/30_stay_clicker.py (val clips only; test clips
        need --final-test and are read only at the one-time test, decision 69); --pred from scripts/33_stays.py
Output: printed summary; with --out: <out>/<name>.json and .md (numbers only, safe for Git; default no files while tuning)

What is measured (docs/method/evaluation_plan.md Level 3; positive class = lingering, lecture S.263):
- Matching: a predicted stay may match a GT stay only inside a spatial gate: the GT bee's position (start, waypoints,
  end, linearly interpolated) at the predicted start and end frames lies within --gate px of the predicted start and end
  point. Among gated pairs with temporal IoU >= --min-tiou (0.1), Hungarian matching maximises the total tIoU.
  Reported: matched share, share with tIoU >= 0.5, fragmentation = predicted stays overlapping (gate + tIoU > 0) one GT stay.
- (a) Dwell time: predicted - true duration on matched GT stays that are fully observed (start and end not censored):
  median, p10/p90 of the absolute and relative error (percentiles, S.40-41); MAE and bias (mean signed error) as
  supplementary numbers. Only GT rows with status done count; open marks (end not clicked yet) are skipped and counted.
- (b) Lingering at tau (provisional until Phase 5): GT lingering = duration > tau; a censored GT stay shorter than tau is
  undecidable, excluded and counted. Predicted lingering = predicted duration > tau. TP = matched pair both lingering;
  FN = GT lingering without a lingering match; FP = predicted lingering without a lingering GT match. P, R, F1, plus AP
  with the predicted duration as score and the prevalence (AP of chance, S.255), and F1 over a tau range.
- (c) Beekeeper number: share of lingering stays = lingering / all stays, predicted vs. true.
- 95 % intervals: cluster bootstrap over stays (a GT stay with its matched prediction is one unit, an unmatched
  prediction another); with one clip these intervals are optimistic (evaluation plan).
- GT stays flagged `wasp` are removed together with their matched prediction; `unsure` stays are kept and counted.
- D5 (--d5): predicted `lost` ends count as censored (default) or as observed ends; this changes which predicted stays
  count as fully observed, not their durations.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FPS = 59.94

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--clip", help="clip id from the clip registry (v2: V1, T1, T3, V1b)")
ap.add_argument("--registry", type=Path, default=ROOT / "config/gt_clips_v2.json", help="clip registry (default config/gt_clips_v2.json)")
ap.add_argument("--zone-px", type=float, default=40, help="width of the slit, front-edge and side bands for the zone diagnosis (default 40)")
ap.add_argument("--pred", type=Path, help="predicted stays CSV (scripts/33_stays.py), or a second GT CSV (human ceiling)")
ap.add_argument("--tau", type=float, default=10.0, help="lingering threshold in s (provisional, default 10; fitted in Phase 5)")
ap.add_argument("--taus", type=float, nargs="*", default=[2, 5, 10, 20, 30], help="tau range for the F1 sensitivity")
ap.add_argument("--gate", type=float, default=40, help="spatial gate in px (default 40 = ~1 bee length in 2123)")
ap.add_argument("--min-tiou", type=float, default=0.1, help="minimal temporal IoU of a match (default 0.1)")
ap.add_argument("--d5", choices=["censored", "ended"], default="censored", help="predicted lost ends: censored (default) or ended")
ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples (default 2000)")
ap.add_argument("--seed", type=int, default=0, help="bootstrap seed (default 0)")
ap.add_argument("--out", type=Path, help="write <name>.json/.md here (e.g. reports/phase4/level3)")
ap.add_argument("--name", help="report name (default: clip + pred file name)")
ap.add_argument("--final-test", action="store_true", help="allow a test clip (one-time test only)")
ap.add_argument("--self-test", action="store_true", help="check the scorer on synthetic stays and stop")
a = ap.parse_args()


# ---------------------------------------------------------------- reading
def read_gt(path):
    """Followed stays only: rows with status `open` (marked, end not clicked yet; stay protocol v1) are not scored."""
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("status", "done") == "open":
                continue
            wps = [tuple(int(v) for v in w.split(":")) for w in r["waypoints"].split(";") if w]
            pts = [(int(r["start_frame"]), float(r["start_x"]), float(r["start_y"]))] + wps + \
                  [(int(r["end_frame"]), float(r["end_x"]), float(r["end_y"]))]
            flags = [x for x in r["flags"].split(";") if x]
            out.append(dict(id=int(r["stay_id"]), s=int(r["start_frame"]), e=int(r["end_frame"]), path=sorted(pts),
                            sc=r["start_censored"] != "no", ec=r["end_censored"] != "no", wasp="wasp" in flags,
                            unsure="unsure" in flags, end_type=r["end_type"], start_type=r["start_type"]))
    return out


def read_pred(path, d5):
    out = []
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and "waypoints" in rows[0]:            # a second GT file (human ceiling)
        return [dict(id=g["id"], s=g["s"], e=g["e"], ps=g["path"][0][1:], pe=g["path"][-1][1:], sc=g["sc"], ec=g["ec"])
                for g in read_gt(path) if not g["wasp"]]
    for r in rows:
        ec = bool(int(r["end_censored"])) and not (d5 == "ended" and r["end_type"] == "lost")
        out.append(dict(id=int(r["stay_id"]), s=int(r["start_frame"]), e=int(r["end_frame"]),
                        ps=(float(r["start_x"]), float(r["start_y"])), pe=(float(r["end_x"]), float(r["end_y"])),
                        sc=bool(int(r["start_censored"])), ec=ec, end_type=r["end_type"]))
    return out


# ---------------------------------------------------------------- matching
def pos(path, f):
    fr = [p[0] for p in path]
    return float(np.interp(f, fr, [p[1] for p in path])), float(np.interp(f, fr, [p[2] for p in path]))


def tiou(g, p):
    inter = min(g["e"], p["e"]) - max(g["s"], p["s"]) + 1
    if inter <= 0:
        return 0.0
    return inter / (max(g["e"], p["e"]) - min(g["s"], p["s"]) + 1)


def gated(g, p, gate):
    for f, pt in ((p["s"], p["ps"]), (p["e"], p["pe"])):
        x, y = pos(g["path"], min(max(f, g["s"]), g["e"]))
        if np.hypot(x - pt[0], y - pt[1]) > gate:
            return False
    return True


def match(gt, pred, gate, min_tiou):
    from ultralytics.utils.ops import linear_sum_assignment  # pinned package, no scipy needed
    T = np.zeros((len(gt), len(pred)))
    frag = np.zeros(len(gt), int)
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            if p["e"] < g["s"] or p["s"] > g["e"]:
                continue
            if gated(g, p, gate):
                t = tiou(g, p)
                frag[i] += t > 0
                if t >= min_tiou:
                    T[i, j] = t
    pairs = {}
    if T.size:
        r, c = linear_sum_assignment(-T)
        pairs = {i: (j, T[i, j]) for i, j in zip(r, c) if T[i, j] > 0}
    return pairs, frag


def cut(stays, hi, is_gt):
    """Scored window (decision 78): stays starting after `hi` are dropped (no new bees were searched there); stays still
    running at `hi` end there and count as right-censored. A prediction's position at `hi` is interpolated between its
    start and end point; a GT stay keeps its clicked path (positions are looked up inside [s, e])."""
    out = []
    for x in stays:
        if x["s"] > hi:
            continue
        if x["e"] > hi:
            x = dict(x)
            if not is_gt:
                u = (hi - x["s"]) / max(x["e"] - x["s"], 1)
                x["pe"] = (x["ps"][0] + u * (x["pe"][0] - x["ps"][0]), x["ps"][1] + u * (x["pe"][1] - x["ps"][1]))
            x["e"], x["ec"], x["end_type"] = hi, True, "window_end"
        out.append(x)
    return out


def coverage(gt, pred, pairs):
    """Tracking on the stay interval (MT/PT/ML after Li et al. 2009 / MOT16; used with sparse GT by Rodriguez et al. 2021):
    share of the GT interval covered by its matched prediction; start/end error in s where the GT end is observed."""
    cov, es, ee = [], [], []
    for i, g in enumerate(gt):
        if i not in pairs:
            cov.append(0.0); continue
        p = pred[pairs[i][0]]
        cov.append(max(0, min(g["e"], p["e"]) - max(g["s"], p["s"]) + 1) / (g["e"] - g["s"] + 1))
        if not g["sc"]:
            es.append((p["s"] - g["s"]) / FPS)
        if not g["ec"]:
            ee.append((p["e"] - g["e"]) / FPS)
    cov, es, ee = np.array(cov), np.array(es), np.array(ee)
    q = lambda x, k: float(np.percentile(np.abs(x), k)) if len(x) else float("nan")
    return dict(mostly_tracked=float((cov >= 0.8).mean()) if len(cov) else float("nan"),
                mostly_lost=float((cov < 0.2).mean()) if len(cov) else float("nan"),
                start_err_n=len(es), start_abs_err_median=q(es, 50), start_abs_err_p90=q(es, 90),
                end_err_n=len(ee), end_abs_err_median=q(ee, 50), end_abs_err_p90=q(ee, 90))


def zone(x, y, roi, px):
    """Where on the board a GT stay ended: slit band (top edge), front edge (bottom edge), image side, open board."""
    top, bottom = min(p[1] for p in roi), max(p[1] for p in roi)
    if y - top < px:
        return "slit band"
    if bottom - y < px:
        return "front edge"
    if x < px or x > 1080 - px:
        return "image side"
    return "open board"


def zones(gt, pred, pairs, roi, px):
    """Diagnosis (decision 78): for GT stays by end zone, how many the tracker found and how well (no tuning target)."""
    out = {}
    for i, g in enumerate(gt):
        if g["end_type"] == "window_end":
            continue
        z = zone(*g["path"][-1][1:], roi, px)
        d = out.setdefault(z, dict(n=0, matched=0, matched_tiou50=0, err=[]))
        d["n"] += 1
        if i in pairs:
            d["matched"] += 1
            d["matched_tiou50"] += pairs[i][1] >= 0.5
            if not (g["sc"] or g["ec"]):
                d["err"].append(abs(dur(pred[pairs[i][0]]) - dur(g)))
    return {z: dict(n=d["n"], matched=d["matched"], matched_tiou50=d["matched_tiou50"], dwell_n=len(d["err"]),
                    dwell_abs_err_median=float(np.median(d["err"])) if d["err"] else float("nan")) for z, d in out.items()}


# ---------------------------------------------------------------- metrics
dur = lambda s: (s["e"] - s["s"] + 1) / FPS


def units(gt, pred, pairs):
    """One unit per GT stay (with its match or None) and per unmatched prediction."""
    used = {j for j, _ in pairs.values()}
    U = [(g, pred[pairs[i][0]] if i in pairs else None, pairs[i][1] if i in pairs else 0.0) for i, g in enumerate(gt)]
    return U + [(None, p, 0.0) for j, p in enumerate(pred) if j not in used]


def lingering(U, tau):
    tp = fp = fn = und = 0
    gt_l = gt_all = pr_l = pr_all = 0
    for g, p, _ in U:
        gl = None
        if g is not None:
            d = dur(g)
            gl = True if d > tau else (None if (g["sc"] or g["ec"]) else False)   # censored and short: undecidable
            und += gl is None
            gt_all += 1
            gt_l += gl is True
        pl = None if p is None else dur(p) > tau
        if p is not None:
            pr_all += 1
            pr_l += pl
        if gl is None and g is not None:
            continue
        if gl and pl:
            tp += 1
        elif gl:
            fn += 1
        elif pl:
            fp += 1
    P = tp / (tp + fp) if tp + fp else float("nan")
    R = tp / (tp + fn) if tp + fn else float("nan")
    F = 2 * P * R / (P + R) if tp else 0.0
    return dict(tp=tp, fp=fp, fn=fn, undecidable=und, P=P, R=R, F1=F, share_true=gt_l / gt_all if gt_all else float("nan"),
                share_pred=pr_l / pr_all if pr_all else float("nan"), stays_true=gt_all, stays_pred=pr_all, ling_true=gt_l, ling_pred=pr_l)


def ap_duration(U, tau):
    """AP for 'lingering' with the predicted duration as score; GT positives without a match are missed for good."""
    items, npos = [], 0
    for g, p, _ in U:
        gl = None if g is None else (True if dur(g) > tau else (None if (g["sc"] or g["ec"]) else False))
        if g is not None and gl is None:
            continue
        npos += bool(gl)
        if p is not None:
            items.append((dur(p), bool(gl)))
    if not npos:
        return float("nan"), float("nan")
    items.sort(key=lambda x: -x[0])
    tp = np.cumsum([x[1] for x in items]); k = np.arange(1, len(items) + 1)
    prec, rec = tp / k, tp / npos
    ap_, prev_r = 0.0, 0.0
    for i in range(len(items)):                      # area under the step curve, interpolated precision
        if items[i][1]:
            ap_ += (rec[i] - prev_r) * prec[i:].max(); prev_r = rec[i]
    n_dec = sum(1 for g, p, _ in U if p is not None and not (g is not None and (dur(g) <= tau and (g["sc"] or g["ec"]))))
    return ap_, npos / max(n_dec, 1)


def dwell(U):
    e = np.array([(dur(p) - dur(g), (dur(p) - dur(g)) / dur(g)) for g, p, _ in U
                  if g is not None and p is not None and not (g["sc"] or g["ec"])]).reshape(-1, 2)
    return e


def score(gt, pred, tau, taus, gate, min_tiou, boot, seed):
    pairs, frag = match(gt, pred, gate, min_tiou)
    U = units(gt, pred, pairs)
    L = lingering(U, tau)
    AP, prev = ap_duration(U, tau)
    E = dwell(U)
    q = lambda x, p: float(np.percentile(x, p)) if len(x) else float("nan")
    res = dict(n_gt=len(gt), n_pred=len(pred), matched=len(pairs), matched_tiou50=sum(t >= 0.5 for _, t in pairs.values()),
               fragmentation_median=float(np.median(frag)) if len(frag) else float("nan"),
               fragmentation_p90=q(frag, 90), gt_without_overlap=int((frag == 0).sum()),
               dwell_n=len(E), dwell_err_median=q(E[:, 0], 50), dwell_abs_err_median=q(np.abs(E[:, 0]), 50),
               dwell_abs_err_p90=q(np.abs(E[:, 0]), 90), dwell_rel_err_median=q(E[:, 1], 50),
               dwell_rel_err_p10=q(E[:, 1], 10), dwell_rel_err_p90=q(E[:, 1], 90),
               dwell_mae=float(np.mean(np.abs(E[:, 0]))) if len(E) else float("nan"),       # supplementary: means move
               dwell_bias=float(np.mean(E[:, 0])) if len(E) else float("nan"),              # with outliers (S.40-41)
               gt_start_censored=sum(g["sc"] for g in gt), gt_end_censored=sum(g["ec"] for g in gt),
               tau=tau, **L, AP=AP, prevalence=prev, f1_over_tau={str(t): lingering(U, t)["F1"] for t in taus})
    rng = np.random.default_rng(seed)
    B = {k: [] for k in ("F1", "P", "R", "share_true", "share_pred", "dwell_abs_err_median")}
    for _ in range(boot):
        Ub = [U[i] for i in rng.integers(0, len(U), len(U))]
        Lb = lingering(Ub, tau)
        for k in ("F1", "P", "R", "share_true", "share_pred"):
            B[k].append(Lb[k])
        Eb = dwell(Ub)
        B["dwell_abs_err_median"].append(np.median(np.abs(Eb[:, 0])) if len(Eb) else np.nan)
    res["ci95"] = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in B.items()}
    sd = np.array(B["share_pred"]) - np.array(B["share_true"])
    res["share_diff"] = L["share_pred"] - L["share_true"]
    res["ci95"]["share_diff"] = [float(np.nanpercentile(sd, 2.5)), float(np.nanpercentile(sd, 97.5))]
    return res


# ---------------------------------------------------------------- self-test
if a.self_test:
    def G(i, s, e, x=500, y=900, sc=False, ec=False):
        return dict(id=i, s=s, e=e, path=[(s, x, y), (e, x, y)], sc=sc, ec=ec, wasp=False, unsure=False, end_type="", start_type="")

    def P(i, s, e, x=500, y=900, sc=False, ec=False):
        return dict(id=i, s=s, e=e, ps=(x, y), pe=(x, y), sc=sc, ec=ec, end_type="")
    f = lambda sec: int(round(sec * FPS))
    gt = [G(1, 0, f(20), x=100), G(2, f(5), f(6), x=300), G(3, f(10), f(40), x=600), G(4, f(50), f(52), x=900),
          G(5, f(60), f(63), x=200, ec=True)]            # 5: censored, 3 s < tau -> undecidable
    # GT1 20 s ~ pred1 19 s (TP); GT2 short ~ pred2 (TN); GT3 30 s split into pred3 5 s (tIoU 0.17) + pred4 19 s
    # (tIoU 0.63): Hungarian takes pred4 -> TP, pred3 stays unmatched but short (no FP); GT4 never predicted (short);
    # GT5 censored and 3 s -> undecidable; pred5 15 s without GT -> FP.
    pred = [P(1, 0, f(19), x=105), P(2, f(5), f(6), x=300), P(3, f(10), f(15), x=600), P(4, f(21), f(40), x=605),
            P(5, f(70), f(85), x=1000), P(6, f(60), f(63), x=200)]
    r = score(gt, pred, 10, [10], 40, 0.1, 200, 0)
    checks = {"matched 4": r["matched"] == 4, "GT3 split in 2 -> max fragmentation 2": max(match(gt, pred, 40, 0.1)[1]) == 2,
              "TP 2": r["tp"] == 2, "FN 0": r["fn"] == 0, "FP 1": r["fp"] == 1, "undecidable 1": r["undecidable"] == 1,
              "share_true 2/5": abs(r["share_true"] - 0.4) < 1e-9, "share_pred 3/6": abs(r["share_pred"] - 0.5) < 1e-9,
              "dwell n 3 (GT1-3)": r["dwell_n"] == 3, "GT4 has no overlap": r["gt_without_overlap"] == 1,
              "dwell errors -1, 0, -11 s -> MAE 4, bias -4": abs(r["dwell_mae"] - 4) < 0.05 and abs(r["dwell_bias"] + 4) < 0.05,
              "GT end-censored 1": r["gt_end_censored"] == 1,
              "gate rejects a far prediction": not gated(gt[0], P(9, 0, f(19), x=300), 40),
              "window cut: start after -> dropped, running -> censored at the cut": [
                  (x["e"], x["ec"]) for x in cut([G(1, 0, f(20)), G(2, f(5), f(6)), G(3, f(12), f(14))], f(10), True)]
                  == [(f(10), True), (f(6), False)],
              "coverage: GT1 95 %, GT2 100 %, GT3 63 %, GT4 unmatched, GT5 100 % -> mostly tracked 3 of 5":
                  abs(coverage(gt, pred, match(gt, pred, 40, 0.1)[0])["mostly_tracked"] - 3 / 5) < 1e-9,
              "window cut moves the predicted end point along the line": cut([dict(P(1, 0, 100), ps=(0, 0), pe=(100, 0))], 50,
                                                                              False)[0]["pe"] == (50.0, 0.0)}
    for k, ok in checks.items():
        print(("ok   " if ok else "FAIL ") + k)
    sys.exit(0 if all(checks.values()) else 1)

# ---------------------------------------------------------------- run
if not (a.clip and a.pred):
    sys.exit("Stopped: give --clip and --pred (or --self-test)")
clips = {c["id"]: c for c in json.loads(a.registry.read_text())["clips"]}
c = clips[a.clip]
if c["role"] == "test" and not a.final_test:
    sys.exit("Stopped: test stay answers are read only at the one-time test (decision 69)")
seqs = c["seqs"]
name = f"{c['id']}_rec{c['rec']}_seq{seqs[0]:03d}-{seqs[-1]:03d}" + ("_pass2" if c.get("pass") == 2 else "")
gt_path = ROOT / "data/ground_truth" / ("test" if c["role"] == "test" else "") / f"stays_{name}.csv"
if not gt_path.exists():
    sys.exit(f"Stopped: {gt_path.relative_to(ROOT)} not found (clicked yet?)")
gmeta = json.loads(gt_path.with_suffix(".meta.json").read_text())
if not gmeta.get("done"):
    print(f"Note: {c['id']} is not marked done yet ({gmeta.get('n_stays')} stays, furthest frame {gmeta.get('furthest_frame')}); "
          "scores cover the part clicked so far only.")
lo, hi = gmeta["window_frames"]
if "window_s" in c:                                       # scored part from the registry (decision 78), not from the
    lo, hi = int(round(c["window_s"][0] * FPS)), int(round(c["window_s"][1] * FPS)) - 1   # clicker's meta file
if "eval_until_s" in c:
    hi = min(hi, lo + int(round(c["eval_until_s"] * FPS)) - 1)
gt_all = cut(read_gt(gt_path), hi, True)
n_open = sum(1 for row in csv.DictReader(open(gt_path, newline="")) if row.get("status") == "open")
gt = [g for g in gt_all if not g["wasp"]]
pred = cut([p for p in read_pred(a.pred if a.pred.is_absolute() else ROOT / a.pred, a.d5) if p["e"] >= lo and p["s"] <= hi], hi, False)
if not gmeta.get("done"):                                 # only the part of the clip that was clicked
    ff = gmeta.get("furthest_frame", hi)
    pred = [p for p in pred if p["s"] <= ff]
pairs, _ = match(gt_all, pred, a.gate, a.min_tiou)        # predictions matched to wasps leave with them
wasp_pred = {pairs[i][0] for i, g in enumerate(gt_all) if g["wasp"] and i in pairs}
pred = [p for j, p in enumerate(pred) if j not in wasp_pred]
r = score(gt, pred, a.tau, a.taus, a.gate, a.min_tiou, a.boot, a.seed)
roi = json.loads((ROOT / "config/roi.json").read_text())["recordings"][str(c["rec"])]["polygon"]
pairs_r = match(gt, pred, a.gate, a.min_tiou)[0]
r["zones"] = zones(gt, pred, pairs_r, roi, a.zone_px)
r.update(coverage(gt, pred, pairs_r))
r["scored_frames"] = [lo, hi]
r.update(clip=a.clip, gt=str(gt_path.relative_to(ROOT)), pred=str(a.pred), wasps_removed=len(gt_all) - len(gt),
         unsure=sum(g["unsure"] for g in gt), gt_open_not_scored=n_open, d5=a.d5, gate=a.gate, min_tiou=a.min_tiou, gt_done=bool(gmeta.get("done")))
ci = lambda k: f"[{r['ci95'][k][0]:.2f}, {r['ci95'][k][1]:.2f}]"
print(f"{a.clip}: GT stays {r['n_gt']} (wasps removed {r['wasps_removed']}, unsure {r['unsure']}, start-censored "
      f"{r['gt_start_censored']}, end-censored {r['gt_end_censored']}; marked but not followed yet, not scored: {n_open}), "
      f"predicted {r['n_pred']}")
print(f"  matched {r['matched']} ({r['matched_tiou50']} with tIoU >= 0.5); GT stays without any overlapping prediction {r['gt_without_overlap']}; "
      f"fragmentation median {r['fragmentation_median']:.0f}, p90 {r['fragmentation_p90']:.0f}")
print(f"  dwell error on {r['dwell_n']} fully observed stays: median {r['dwell_err_median']:+.2f} s, |err| median "
      f"{r['dwell_abs_err_median']:.2f} s {ci('dwell_abs_err_median')}, p90 {r['dwell_abs_err_p90']:.2f} s; relative median "
      f"{r['dwell_rel_err_median']:+.0%} (p10 {r['dwell_rel_err_p10']:+.0%}, p90 {r['dwell_rel_err_p90']:+.0%}); "
      f"MAE {r['dwell_mae']:.2f} s, bias (mean signed) {r['dwell_bias']:+.2f} s")
print(f"  lingering at tau {a.tau:g} s (provisional): P {r['P']:.2f} {ci('P')}, R {r['R']:.2f} {ci('R')}, F1 {r['F1']:.2f} {ci('F1')}; "
      f"AP {r['AP']:.2f} (chance {r['prevalence']:.2f}); TP {r['tp']} FP {r['fp']} FN {r['fn']}, undecidable {r['undecidable']}")
print(f"  share lingering: true {r['share_true']:.2f} {ci('share_true')} ({r['ling_true']}/{r['stays_true']}), predicted "
      f"{r['share_pred']:.2f} {ci('share_pred')} ({r['ling_pred']}/{r['stays_pred']}); difference {r['share_diff']:+.2f} {ci('share_diff')}")
print(f"  tracking on the stay interval: mostly tracked (>= 80 % covered by one prediction) {r['mostly_tracked']:.0%}, "
      f"mostly lost (< 20 %) {r['mostly_lost']:.0%}; |start err| median {r['start_abs_err_median']:.2f} s (p90 "
      f"{r['start_abs_err_p90']:.2f}, n {r['start_err_n']}), |end err| median {r['end_abs_err_median']:.2f} s (p90 "
      f"{r['end_abs_err_p90']:.2f}, n {r['end_err_n']})")
print(f"  scored frames {r['scored_frames'][0]}-{r['scored_frames'][1]} ({(r['scored_frames'][1] - r['scored_frames'][0] + 1) / FPS:.0f} s); "
      f"where GT stays ended (zone diagnosis, +-{a.zone_px:g} px bands):")
for z, d in sorted(r["zones"].items(), key=lambda kv: -kv[1]["n"]):
    print(f"    {z:11s} n {d['n']:3d}, found {d['matched']:3d} ({d['matched'] / max(d['n'], 1):.0%}), tIoU>=0.5 {d['matched_tiou50']:3d}, "
          f"|dwell err| median {d['dwell_abs_err_median']:.1f} s on {d['dwell_n']} fully observed")
print("  F1 over tau: " + ", ".join(f"{t} s {v:.2f}" for t, v in r["f1_over_tau"].items()))
if a.out:
    out = a.out if a.out.is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    nm = a.name or f"{a.clip}__{Path(a.pred).parent.name}__{Path(a.pred).stem}"
    (out / f"{nm}.json").write_text(json.dumps(r, indent=1, default=float))
    print("wrote", (out / f"{nm}.json").relative_to(ROOT))
