"""Why are 81 % of the 2125 arrivals censored? Decomposition, slit/break typing candidates, hand-only crowding groups.

Run:  .venv/bin/python scripts/60_censoring_audit.py            (~10 min: writes missing candidate stays files first)
Input:  frozen P1 stays of the whole recordings and of V1 (data/tracks/<clip>/y26s_l12_n40_s0__bytetrack_b1s__P1/),
        hand stays of V1 (val) and TR01-TR03 (train) in data/ground_truth/, config/roi.json
Output: reports/tracking/censoring_audit/summary.md + summary.json (numbers only, safe for Git); new candidate stays files
        next to the frozen ones in data/tracks/ (never overwritten, scripts/33_stays.py refuses that)

After the one-time test (decision 98), exploratory, decision 114. No test clip and no test hand file is read here.
Questions (David, 30.11.): is the 81 % censoring a bug of the crowd rule (k = 2 neighbours within one bee length) or of the
slit band, and does a better typing rule bring the share closer to the hand truth?
1. Decomposition of the censored arrival ends of the frozen stays: zone on the board (slit band <= 0.63 bee lengths below
   the ROI top edge, 0.63-1.5 below it, front edge <= 1 bee length, open board, image side) and whether another stay
   starts within 1 s and 1 bee length of the end (a track break: the bee goes on as a new piece). Same for the
   observed 'entered_hive' ends. Where hand-clicked V1/TR bees really vanish into the hive (depth below the top edge).
2. Candidates C1-C6 (fixed before any result, 30.11.): fragment rule (`33_stays.py --frag-gap-s/--frag-dist`), slit band
   widened to 1.5 bee lengths (`--hive-px 60`, from the hand ends of V1 and TR01-TR03), front-edge zone
   (`--front-px 40`), crowd rule off (`--crowd-k 99`). Measures on V1 (0-30 s, P1 tracks unchanged): M1 arrival-event F1
   against the hand arrivals (one-to-one, 1 s, 40 px, as scripts/59_event_counts.py), M2 censored share of the arrivals
   against the hand (0.38), M3 headline share error (scripts/36_eval_stays.py, 3-s block bootstrap, paired with P1).
   Rule: adopted only if M1 > P1, M2 closer to the hand, and |M3| not worse beyond the paired interval; best M1 wins.
3. The two slit-consistent candidates on the whole recordings: Kaplan-Meier S(12 s) of arrivals > 0.25 s (lost =
   censored), cluster bootstrap over 30-s sequences (B 1000), same population as scripts/50_share.py.
4. Hand-only crowding groups on V1: thirds of the hand bees by the median distance to the nearest other clicked bee
   (positions interpolated between clicks every 10 frames), mostly tracked (>= 80 % covered) per third, bootstrap over
   bees. Counter-check of the detector-based 'rarely / often hidden' groups (answer 128).
"""
import argparse
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--boot", type=int, default=1000, help="bootstrap draws for the whole-recording shares (default 1000)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="reports/tracking/censoring_audit", help="output folder")
a = ap.parse_args()

FPS, TAU, T0, SEQ = 60000 / 1001, 12.0, 0.25, 1800
HI = int(round(30 * FPS)) - 1
BL = {2123: 40, 2125: 60}
ROI = json.loads((ROOT / "config/roi.json").read_text())["recordings"]
RUN = "y26s_l12_n40_s0__bytetrack_b1s__P1"
DIRS = {2123: ROOT / f"data/tracks/rec2123_seq015-089/{RUN}", 2125: ROOT / f"data/tracks/rec2125_seq000-020/{RUN}",
        "V1": ROOT / f"data/tracks/rec2123_seq063-065/{RUN}"}
P1 = ["--relink-mode", "global", "--relink-gap-s", "1", "--relink-dist", "20", "--relink-overlap-s", "0", "--relink-hive", "0",
      "--bee-scale"]
FR = ["--frag-gap-s", "1", "--frag-dist", "40"]
CANDS = {"P1 (frozen)": [], "C1 fragment rule": FR, "C2 C1 + slit band 1.5 bee": FR + ["--hive-px", "60"],
         "C3 C2 + front edge": FR + ["--hive-px", "60", "--front-px", "40"],
         "C4 C3, crowd rule off": FR + ["--hive-px", "60", "--front-px", "40", "--crowd-k", "99"],
         "C5 C3, fragment 60 px": ["--frag-gap-s", "1", "--frag-dist", "60", "--hive-px", "60", "--front-px", "40"],
         "C6 C4, fragment 2 s": ["--frag-gap-s", "2", "--frag-dist", "40", "--hive-px", "60", "--front-px", "40", "--crowd-k", "99"]}
GT = {c: ROOT / f"data/ground_truth/stays_{c}.csv" for c in
      ("V1_rec2123_seq063-065", "TR01_rec2123_seq016-016", "TR02_rec2123_seq038-038", "TR03_rec2123_seq056-056")}
rng = np.random.default_rng(a.seed)
py = str(ROOT / ".venv/bin/python")


def stays_file(key, extra):
    """Path of the stays file for these settings; written by scripts/33_stays.py if missing (never overwritten)."""
    args = ["--tracks", str(DIRS[key]), *P1, *extra]
    name = subprocess.run([py, "scripts/33_stays.py", *args, "--print-tag"], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()
    if not (DIRS[key] / name).exists():
        subprocess.run([py, "scripts/33_stays.py", *args], cwd=ROOT, capture_output=True, check=True)
    return DIRS[key] / name


def line(rec, i, j, x):
    (x0, y0), (x1, y1) = ROI[str(rec)]["polygon"][i], ROI[str(rec)]["polygon"][j]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


depth = lambda rec, x, y: (y - line(rec, 0, 1, x)) / BL[rec]          # bee lengths below the ROI top edge
to_front = lambda rec, x, y: (line(rec, 3, 2, x) - y) / BL[rec]       # bee lengths above the ROI front edge


def read_pred(path, rec, window=None):
    out = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            s, e = int(r["start_frame"]), int(r["end_frame"])
            if rec == 2125 and s // SEQ == 0 and s % SEQ < 600:        # camera set-up (split_v1), as scripts/50_share.py
                continue
            if window is not None and s > window:
                continue
            out.append(dict(s=s, e=e, t=(e - s + 1) / FPS, sc=r["start_censored"] == "1", ec=r["end_censored"] == "1",
                            st=r["start_type"], et=r["end_type"], ps=(float(r["start_x"]), float(r["start_y"])),
                            pe=(float(r["end_x"]), float(r["end_y"])), seq=s // SEQ))
    return out


def read_hand(path):
    out = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("status") == "open" or "wasp" in r["flags"].split(";"):
                continue
            out.append(dict(id=int(r["stay_id"]), s=int(r["start_frame"]), e=int(r["end_frame"]), st=r["start_type"],
                            et=r["end_type"], sc=r["start_censored"] != "no", ec=r["end_censored"] != "no",
                            ps=(float(r["start_x"]), float(r["start_y"])), pe=(float(r["end_x"]), float(r["end_y"])),
                            wp=r["waypoints"]))
    return out


def km(t, ev, tau=TAU):
    o = np.argsort(t, kind="stable")
    S, n = 1.0, len(t)
    for i, (ti, ei) in enumerate(zip(t[o], ev[o])):
        if ti > tau:
            break
        if ei:
            S *= 1 - 1 / (n - i)
    return S


def pct(x):
    return f"{100 * x:.0f} %"


res, md = {}, []

# ---- 1. decomposition of the frozen stays
ZONES = ["slit band (<= 0.63 bee)", "below the slit (0.63-1.5 bee)", "front edge (<= 1 bee)", "open board", "image side"]


def zone(rec, s):
    if s["et"] == "image_border":
        return ZONES[4]
    d = depth(rec, *s["pe"])
    return ZONES[0] if d <= 0.63 else ZONES[1] if d <= 1.5 else ZONES[2] if to_front(rec, *s["pe"]) <= 1 else ZONES[3]


dec = {}
for key in (2123, 2125, "V1"):
    rec = 2123 if key == "V1" else key
    S = read_pred(stays_file(key, []), rec, HI if key == "V1" else None)
    st_ = np.array([[s["s"], *s["ps"]] for s in S])
    for k, s in enumerate(S):
        fe, (xe, ye) = s["e"], s["pe"]
        m = (np.abs(st_[:, 0] - fe) <= FPS) & (np.hypot(st_[:, 1] - xe, st_[:, 2] - ye) <= BL[rec])
        m[k] = False                                                    # not the stay's own start
        s["brk"] = bool(m.any())
        s["zone"] = zone(rec, s)
    arr = [s for s in S if not s["sc"] and s["t"] > T0]
    cen = [s for s in arr if s["ec"]]
    hive = [s for s in arr if s["et"] == "entered_hive"]
    dec[str(key)] = dict(arrivals=len(arr), censored=len(cen) / len(arr), censored_break=sum(s["brk"] for s in cen) / len(cen),
                         hive_ends=len(hive), hive_break=sum(s["brk"] for s in hive) / max(1, len(hive)),
                         end_types=dict(Counter(s["et"] for s in arr).most_common()),
                         zones={z: dict(share_of_arrivals=sum(s["zone"] == z for s in cen) / len(arr),
                                        n=sum(s["zone"] == z for s in cen),
                                        break_share=(sum(s["brk"] for s in cen if s["zone"] == z)
                                                     / max(1, sum(s["zone"] == z for s in cen)))) for z in ZONES})
res["decomposition"] = dec
hand_depth = {}
for c, p in GT.items():
    H = read_hand(p)
    hand_depth[c.split("_")[0]] = dict(
        entered_hive=[round(depth(2123, *h["pe"]), 2) for h in H if h["et"] == "entered_hive"],
        into_crowd=[round(depth(2123, *h["pe"]), 2) for h in H if h["et"] == "into_crowd"])
allhive = np.array([d for v in hand_depth.values() for d in v["entered_hive"]])
res["hand_hive_depth"] = dict(n=len(allhive), median=float(np.median(allhive)), p10=float(np.percentile(allhive, 10)),
                              p90=float(np.percentile(allhive, 90)), inside_band=float(np.mean(allhive <= 0.63)),
                              inside_1_5=float(np.mean(allhive <= 1.5)))

# ---- 2. candidates on V1
from ultralytics.utils.ops import linear_sum_assignment  # noqa: E402  pinned package, no scipy needed


def match(A, B, tol=1.0, gate=40.0):
    if not A or not B:
        return 0
    M = np.full((len(A), len(B)), 1e6)
    for i, x in enumerate(A):
        for j, y in enumerate(B):
            dt, dd = abs(x["s"] - y["s"]) / FPS, np.hypot(x["ps"][0] - y["ps"][0], x["ps"][1] - y["ps"][1])
            if dt <= tol and dd <= gate:
                M[i, j] = dt / tol + dd / gate
    r, c = linear_sum_assignment(M)
    return int((M[r, c] < 1e6).sum())


HV = [h for h in read_hand(GT["V1_rec2123_seq063-065"]) if h["s"] <= HI and not h["sc"] and h["st"] != "clip_start"]
hand_cens = sum(h["ec"] for h in HV) / len(HV)
cand, boots = {}, {}
for name, extra in CANDS.items():
    f = stays_file("V1", extra)
    P = [s for s in read_pred(f, 2123, HI) if not s["sc"] and s["t"] > T0]
    m = match(HV, P)
    bp = ROOT / a.out / f"_boot_{name.split()[0]}.json"
    bp.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([py, "scripts/36_eval_stays.py", "--clip", "V1", "--pred", str(f), "--click-lag", "15", "--pred-min-s", "0.25",
                    "--paired-block-s", "3", "--boot", "2000", "--seed", "0", "--save-boot", str(bp)], cwd=ROOT,
                   capture_output=True, check=True)
    boots[name] = json.loads(bp.read_text())
    bp.unlink()
    d = np.array(boots[name]["km_known_diff"], float)
    cand[name] = dict(args=extra, arrivals=len(P), matched=m, event_f1=2 * m / (len(HV) + len(P)),
                      censored=sum(s["ec"] for s in P) / len(P), start_types=dict(Counter(s["st"] for s in P).most_common()),
                      share_err_median=float(np.nanmedian(d)), share_err_ci=[float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))])
d0 = np.abs(np.array(boots["P1 (frozen)"]["km_known_diff"], float))
for name in CANDS:
    dd = np.abs(np.array(boots[name]["km_known_diff"], float)) - d0
    c = cand[name]
    c["d_abs_err_ci"] = [float(np.nanpercentile(dd, 2.5)), float(np.nanpercentile(dd, 97.5))]
    p1 = cand["P1 (frozen)"]
    c["passes"] = (name != "P1 (frozen)" and c["event_f1"] > p1["event_f1"]
                   and abs(c["censored"] - hand_cens) < abs(p1["censored"] - hand_cens) and c["d_abs_err_ci"][0] <= 0)
res["candidates_V1"] = dict(hand_arrivals=len(HV), hand_censored=hand_cens, candidates=cand)

# ---- 3. whole recordings
whole = {}
for rec in (2123, 2125):
    for name in ("P1 (frozen)", "C2 C1 + slit band 1.5 bee", "C3 C2 + front edge"):
        A = [s for s in read_pred(stays_file(rec, CANDS[name]), rec) if not s["sc"] and s["t"] > T0]
        t, ev = np.array([s["t"] for s in A]), np.array([not s["ec"] for s in A])
        lost_end = ev | np.array([s["et"] == "lost" for s in A])
        cl = np.array([s["seq"] for s in A])
        u, idx_by = np.unique(cl), {c: np.where(cl == c)[0] for c in np.unique(cl)}
        bs = []
        for _ in range(a.boot):
            idx = np.concatenate([idx_by[c] for c in rng.choice(u, len(u))])
            bs.append(km(t[idx], ev[idx]))
        whole[f"{rec} | {name}"] = dict(arrivals=len(A), censored=float(1 - ev.mean()), share=km(t, ev),
                                        ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                        share_lost_ended=km(t, lost_end), end_types=dict(Counter(s["et"] for s in A).most_common(5)))
res["whole_recordings"] = whole

# ---- 4. hand-only crowding thirds on V1
HA = read_hand(GT["V1_rec2123_seq063-065"])
frames = np.arange(0, HI + 1, 10)
pos = {}
for h in HA:
    pts = sorted({(h["s"], *h["ps"]), (h["e"], *h["pe"])} | {tuple(map(float, w.split(":"))) for w in h["wp"].split(";") if w})
    f, x, y = (np.array([p[k] for p in pts]) for k in range(3))
    fr = frames[(frames >= f[0]) & (frames <= f[-1])]
    pos[h["id"]] = dict(zip(fr, zip(np.interp(fr, f, x), np.interp(fr, f, y))))
nn = {}
for k, pk in pos.items():
    d = [min([np.hypot(x - p[fr][0], y - p[fr][1]) for j, p in pos.items() if j != k and fr in p] or [999.0]) for fr, (x, y) in pk.items()]
    if d:
        nn[k] = float(np.median(d)) / BL[2123]
dump = ROOT / a.out / "_v1_dump.csv"
subprocess.run([py, "scripts/36_eval_stays.py", "--clip", "V1", "--pred", str(stays_file("V1", [])), "--click-lag", "15",
                "--pred-min-s", "0.25", "--boot", "50", "--dump", str(dump)], cwd=ROOT, capture_output=True, check=True)
with open(dump, newline="") as fh:
    cov = {int(r["gt_id"]): float(r["coverage"] or 0) for r in csv.DictReader(fh)}
dump.unlink()
keys = [k for k in cov if k in nn]
v, c_ = np.array([nn[k] for k in keys]), np.array([cov[k] for k in keys])
g = np.digitize(-v, np.quantile(-v, [1 / 3, 2 / 3]))
thirds = {}
for gi, lab in enumerate(["least crowded third", "middle third", "most crowded third"]):
    mt = (c_[g == gi] >= 0.8).astype(float)
    bs = [rng.choice(mt, len(mt)).mean() for _ in range(2000)]
    thirds[lab] = dict(n=int(len(mt)), nn_median_bee=float(np.median(v[g == gi])), mostly_tracked=float(mt.mean()),
                       ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
res["hand_only_crowding_V1"] = thirds

# ---- report
(ROOT / a.out).mkdir(parents=True, exist_ok=True)
(ROOT / a.out / "summary.json").write_text(json.dumps(res, indent=1))
md += ["# Why 81 % of the 2125 arrivals are censored (after the one-time test, exploratory)", "",
       "Generated by `scripts/60_censoring_audit.py` (decision 114). No test clip or test hand file read. Frozen numbers "
       "(decision 98) unchanged; the candidates are new stays files next to the frozen ones.", "",
       "## 1. Where the censored arrival ends lie (frozen P1 stays, arrivals > 0.25 s)", "",
       "'Break' = another stay starts within 1 s and 1 bee length of the end: the track broke, the bee goes on as a new piece.", "",
       "| | 2123 | 2125 | V1 (val, 30 s) |", "|---|---|---|---|"]
D = [dec["2123"], dec["2125"], dec["V1"]]
md += [f"| arrivals | {' | '.join(str(x['arrivals']) for x in D)} |",
       f"| censored | {' | '.join(pct(x['censored']) for x in D)} |",
       f"| censored ends that are breaks | {' | '.join(pct(x['censored_break']) for x in D)} |"]
for z in ZONES:
    md.append(f"| censored in {z}, share of arrivals (breaks) | " + " | ".join(
        f"{pct(x['zones'][z]['share_of_arrivals'])} ({pct(x['zones'][z]['break_share'])})" for x in D) + " |")
md += [f"| 'entered_hive' ends (observed) | {' | '.join(str(x['hive_ends']) for x in D)} |",
       f"| of these breaks (a new piece starts there) | {' | '.join(pct(x['hive_break']) for x in D)} |", "",
       f"Hand-clicked 'into the hive' ends (V1 + TR01-TR03, n {res['hand_hive_depth']['n']}): median "
       f"{res['hand_hive_depth']['median']:.2f} bee lengths below the ROI top edge (p10 {res['hand_hive_depth']['p10']:.2f}, "
       f"p90 {res['hand_hive_depth']['p90']:.2f}); inside the frozen band (0.63) {pct(res['hand_hive_depth']['inside_band'])}, "
       f"within 1.5 bee lengths {pct(res['hand_hive_depth']['inside_1_5'])}.", "",
       "## 2. Typing candidates on V1 (rule fixed before the results)", "",
       f"Hand: {len(HV)} arrivals, {pct(hand_cens)} of them censored. Event F1 = one-to-one match of arrival starts "
       "(1 s, 40 px). Share error = headline share (Kaplan-Meier S(12 s), arrivals > 0.25 s) minus hand; 3-s block "
       "bootstrap, paired with P1.", "",
       "| candidate | arrivals | matched | event F1 | censored | share error [95 %] | Δ|error| vs P1 [paired 95 %] | passes |",
       "|---|---|---|---|---|---|---|---|"]
for name, c in cand.items():
    md.append(f"| {name} | {c['arrivals']} | {c['matched']} | {c['event_f1']:.2f} | {pct(c['censored'])} | "
              f"{c['share_err_median']:+.2f} [{c['share_err_ci'][0]:+.2f}, {c['share_err_ci'][1]:+.2f}] | "
              f"[{c['d_abs_err_ci'][0]:+.2f}, {c['d_abs_err_ci'][1]:+.2f}] | {'yes' if c['passes'] else '–' if name.startswith('P1') else 'no'} |")
md += ["", "## 3. Whole recordings with slit-consistent typing (applied, nothing chosen on 2125)", "",
       "| recording | typing | arrivals > 0.25 s | censored | share S(12 s) [95 %] | share, lost = ended | main end types |",
       "|---|---|---|---|---|---|---|"]
for k, w in whole.items():
    md.append(f"| {k} | {w['arrivals']} | {pct(w['censored'])} | {w['share']:.2f} [{w['ci'][0]:.2f}, {w['ci'][1]:.2f}] | "
              f"{w['share_lost_ended']:.2f} | {', '.join(f'{t} {n}' for t, n in w['end_types'].items())} |")
md += ["", "## 4. Hand-only crowding groups on V1 (counter-check of the detector-based groups)", "",
       "| third (median distance to the nearest clicked bee) | n | median distance (bee lengths) | mostly tracked [95 %] |",
       "|---|---|---|---|"]
for lab, t in thirds.items():
    md.append(f"| {lab} | {t['n']} | {t['nn_median_bee']:.2f} | {t['mostly_tracked']:.2f} [{t['ci'][0]:.2f}, {t['ci'][1]:.2f}] |")
(ROOT / a.out / "summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
