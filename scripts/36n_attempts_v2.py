"""Test v2, development: run the tracking attempts of decisions 103/104 on V1 (val) and TR01-TR03 (train) and apply the rule.

Run:  .venv/bin/python scripts/36n_attempts_v2.py --group A3            one group of candidates (A1, A2, A3, C) or all
      .venv/bin/python scripts/36n_attempts_v2.py --group all --workers 4
Out:  reports/tracking/attempts_v2/<name>.json (+ boot/<name>.json), results.csv, summary.md   numbers only
      tracks and stays of the search runs: --scratch (default /tmp/tuersteher_v2), never in data/

Rule (decision 103, fixed before any result): a candidate replaces P1 if on V1 its paired dF1 (lingering, tau 12 s,
3-s block bootstrap, 2,000 draws, seed 0, the same draws for every candidate as in decision 92) has a 95 % interval
above 0 AND its headline share error (Kaplan-Meier on arrivals > 0.25 s) is not worse beyond its paired interval AND its
mostly tracked on the hand-followed train windows TR01-TR03 (pooled bees) is not below P1's. Every run here tracks the
same frames: V1 0-33 s (--max-frames 1980) and the first 15 s of each TR sequence (900 frames), P1 included, so
the comparison is like for like.

Groups (at most 30 settings each, decision 103):
  A1  contact cuts + identity relinking (idTracker / DeepLabCut: cut at encounters, link fragments globally)
  A2  longer identity-aware relinking (gaps 2-3 s, distance growing with the gap)
  A3  appearance in the frame-to-frame assignment: BoT-SORT association with our per-detection vectors as a veto
      (src/tuersteher/reidtrack.py) or a penalty; 'off' = the same tracker without appearance (control)
  C   combinations of the best of each group (filled in after A1-A3)
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--group", default="all", help="A1, A2, A3, C or all")
ap.add_argument("--only", nargs="*", default=None, help="run only these candidate names")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--scratch", default="/tmp/tuersteher_v2")
a = ap.parse_args()

PY = str(ROOT / ".venv/bin/python")
ENV = {**os.environ, **{k: "1" for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TORCH_NUM_THREADS", "MKL_NUM_THREADS")}}
SCR = Path(a.scratch); SCR.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "reports/tracking/attempts_v2"; (OUT / "boot").mkdir(parents=True, exist_ok=True)
EMB0 = "data/archive/models/identity/emb64_tri_gt_tr123_s0_e12"
P1TRK = ["--tracker", "bytetrack", "--buffer-s", "1", "--set", "track_high_thresh=0.6", "new_track_thresh=0.7", "match_thresh=0.7"]
TIGHT = ["--relink-mode", "global", "--relink-gap-s", "1", "--relink-dist", "20", "--relink-overlap-s", "0", "--relink-hive", "0"]
TR = [("TR01", 16), ("TR02", 38), ("TR03", 56)]


def reid(tag, **kv):
    return ["--tracker", "reid", "--buffer-s", "1", "--set"] + [f"{k}={v}" for k, v in kv.items()]


C = {}   # name -> (group, label, tracker args, tracker tag, stay args)
C["P1"] = ("ref", "P1 (ByteTrack + tight stitching)", P1TRK, "P1", TIGHT)
# A3: appearance in the association (tracker changes, P1 stitching after it)
C["A3_off"] = ("A3", "BoT-SORT core, no appearance (control)", reid("off", mode="off"), "reid_off", TIGHT)
for g in (0.2, 0.3, 0.4, 0.5, 0.7):
    C[f"A3_gate{g:g}"] = ("A3", f"appearance veto, cosine distance > {g:g}", reid("", mode="gate", gate=g), f"reid_gate{g:g}", TIGHT)
for g in (0.3, 0.5):
    C[f"A3_gate{g:g}_a0.5"] = ("A3", f"appearance veto > {g:g}, fast-moving average (0.5)", reid("", mode="gate", gate=g, alpha=0.5),
                               f"reid_gate{g:g}_a0.5", TIGHT)
for w in (0.5, 1.0):
    C[f"A3_add{w:g}"] = ("A3", f"appearance penalty w = {w:g}", reid("", mode="add", w=w), f"reid_add{w:g}", TIGHT)
# A2: longer identity-aware relinking on P1 tracks
for gap in (2, 3):
    for v in (10, 20):
        for w in (1, 3):
            C[f"A2_g{gap}_v{v}_w{w}"] = ("A2", f"relink up to {gap} s, +{v} px/s, identity w = {w}", P1TRK, "P1",
                                         ["--relink-mode", "global", "--relink-gap-s", str(gap), "--relink-dist", "20", "--relink-overlap-s", "0",
                                          "--relink-hive", "0", "--relink-speed", str(v), "--relink-embed", EMB0, "--relink-embed-w", str(w)])
# A1: contact cuts + identity relinking on P1 tracks
for cc in (10, 14, 20):
    for e in (0, 1):
        for w in (1, 3):
            C[f"A1_cc{cc}_e{e}_w{w}"] = ("A1", f"cut at contacts < {cc} px" + (" and emergences" if e else "") + f", identity w = {w}",
                                         P1TRK, "P1", TIGHT + ["--cut-contact", str(cc), "--cut-contact-min", "3", "--cut-emerge", str(e),
                                                               "--relink-embed", EMB0, "--relink-embed-w", str(w)])

# Round 2 (decisions 108, 109): research-based; {REV} = the reverse ByteTrack run of the same span
for og in (2, 4):
    for m in (0.3, 0.5):
        C[f"B1_o{og}_x{m:g}"] = ("B", f"hidden under neighbour, {og} s, identity distance <= {m:g}", P1TRK, "P1",
                                 TIGHT + ["--relink-occlusion", str(og), "--relink-embed", EMB0, "--relink-embed-w", "1", "--relink-embed-max", str(m)])
    C[f"B5_o{og}_unique"] = ("B", f"hidden under neighbour, {og} s, only unambiguous 1-in/1-out (anTraX)", P1TRK, "P1",
                             TIGHT + ["--relink-occlusion", str(og), "--relink-occ-unique", "1"])
C["B2_consensus_censor"] = ("B", "forward/backward disagreement censored (BiVOSIA)", P1TRK, "P1", TIGHT + ["--consensus", "{REV}", "--consensus-censor", "1"])

names = [n for n, c in C.items() if n == "P1" or a.group == "all" or c[0] == a.group]
if a.only:
    names = ["P1"] + [n for n in a.only if n in C and n != "P1"]


def run(cmd):
    p = subprocess.run([PY] + cmd, cwd=ROOT, capture_output=True, text=True, env=ENV)
    return p.returncode, p.stdout + p.stderr


def tracks(span_args, trk, tag):
    base = SCR / "tracks"
    code, out = run(["scripts/32_track.py"] + span_args + trk + ["--tag", tag, "--out-root", str(base)])
    for l in out.splitlines():
        if l.startswith("Wrote "):
            return Path(l.split("Wrote ")[1].split("/tracks.csv.gz")[0])
        if "exists and is never overwritten" in l:
            return Path(l.split("Stopped: ")[1].split(" exists")[0])
    raise RuntimeError(out[-800:])


def stays(tdir, args):
    tdir = tdir if tdir.is_absolute() else ROOT / tdir
    code, out = run(["scripts/33_stays.py", "--tracks", str(tdir), "--bee-scale"] + args)
    lines = [l for l in out.splitlines() if l.startswith("Wrote ") or "exists (same" in l]
    if not lines:
        raise RuntimeError(out[-800:])
    l = lines[-1]
    return l.split("Wrote ")[-1] if l.startswith("Wrote ") else l.split("Stopped: ")[1].split(" exists")[0]


def with_rev(span_args, trk, tag, sargs):
    if "{REV}" not in sargs:
        return sargs
    r = tracks(span_args, trk + ["--reverse"], tag)
    return [str(r) if x == "{REV}" else x for x in sargs]


def evaluate(name):
    grp, label, trk, tag, sargs = C[name]
    t = tracks(["--clip", "V1", "--max-frames", "1980"], trk, tag)
    csvp = stays(t, with_rev(["--clip", "V1", "--max-frames", "1980"], trk, tag, sargs))
    code, out = run(["scripts/36_eval_stays.py", "--clip", "V1", "--pred", csvp, "--click-lag", "15", "--boot", str(a.boot), "--seed", "0",
                     "--tau", "12", "--pred-min-s", "0.25", "--paired-block-s", "3", "--save-boot", str(OUT / "boot" / f"{name}.json"),
                     "--out", str(OUT), "--name", name])
    if code:
        raise RuntimeError(out[-800:])
    res = json.loads((OUT / f"{name}.json").read_text())
    tr_mt, tr_n = [], 0
    for clip, seq in TR:
        sp = ["--rec", "2123", "--seqs", str(seq), "--max-frames", "900"]
        tt = tracks(sp, trk, tag)
        cp = stays(tt, with_rev(sp, trk, tag, sargs))
        code, out = run(["scripts/36_eval_stays.py", "--registry", "config/train_tracks_v1.json", "--clip", clip, "--pred", cp,
                         "--click-lag", "15", "--boot", "50", "--tau", "12", "--pred-min-s", "0.25", "--out", str(SCR / "tr"),
                         "--name", f"{clip}_{name}"])
        if code:
            raise RuntimeError(out[-800:])
        r = json.loads((SCR / "tr" / f"{clip}_{name}.json").read_text())
        tr_mt.append(r["mostly_tracked_tiou50"] * r["n_gt"]); tr_n += r["n_gt"]
    res["tr_mostly_tracked"] = sum(tr_mt) / tr_n
    res["tr_n"] = tr_n
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(f"{name}: F1 {res['F1']:.3f} share err {res['km_known_diff']:+.3f} MT {res['mostly_tracked_tiou50']:.3f} "
          f"TR MT {res['tr_mostly_tracked']:.3f}", flush=True)
    return name


(SCR / "tr").mkdir(parents=True, exist_ok=True)
evaluate("P1")                                         # the reference first (tracks are shared by A1/A2)
def safe(n):
    try:
        return evaluate(n)
    except Exception as e:                              # one failing candidate must not stop the night's search
        print(f"{n}: FAILED {str(e)[-300:]}", flush=True)
        return None


with ThreadPoolExecutor(max_workers=a.workers) as ex:
    done = list(ex.map(safe, [n for n in names if n != "P1"]))

# ---------- the rule ----------
res = {n: json.loads((OUT / f"{n}.json").read_text()) for n in C if (OUT / f"{n}.json").exists()}
boot = {n: json.loads((OUT / "boot" / f"{n}.json").read_text()) for n in res}
ci = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]   # noqa: E731
ref, rb = res["P1"], boot["P1"]
rows = []
for n, d in res.items():
    b = boot[n]
    dF1 = np.array(b["F1"]) - np.array(rb["F1"])
    dSh = np.abs(np.array(b["km_known_diff"])) - np.abs(np.array(rb["km_known_diff"]))
    row = dict(name=n, group=C[n][0], label=C[n][1], F1=d["F1"], share_err=d["km_known_diff"], mostly_tracked=d["mostly_tracked_tiou50"],
               tr_mostly_tracked=d["tr_mostly_tracked"], n_pred=d["stays_pred"], dF1=d["F1"] - ref["F1"], dF1_ci=ci(dF1),
               dAbsShare=abs(d["km_known_diff"]) - abs(ref["km_known_diff"]), dAbsShare_ci=ci(dSh),
               dTR=d["tr_mostly_tracked"] - ref["tr_mostly_tracked"])
    if n != "P1":
        ok_f1 = row["dF1_ci"][0] > 0
        ok_sh = row["dAbsShare_ci"][0] <= 0
        ok_tr = row["dTR"] >= 0
        row["adopt"] = ok_f1 and ok_sh and ok_tr
        row["why"] = ("adopted" if row["adopt"] else "not adopted: " + ", ".join(
            x for x, ok in (("F1 not above P1 beyond the paired interval", ok_f1), ("share error worse", ok_sh),
                            ("train-window MT below P1", ok_tr)) if not ok))
    rows.append(row)
rows.sort(key=lambda r: (r["name"] != "P1", -r["F1"]))
with open(OUT / "results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[1].keys()) if len(rows) > 1 else list(rows[0].keys()), extrasaction="ignore")
    w.writeheader(); w.writerows(rows)
L = ["# Test v2, development on V1 (val) and TR01-TR03 (train) – decisions 103/104", "",
     "Rule fixed before any result: paired dF1 interval above 0, headline share error not worse, train-window mostly tracked not lower. "
     f"V1 0-33 s and the first 15 s of each TR sequence for every candidate; tau 12 s, stays > 0.25 s, click lag 15; 3-s block bootstrap, {a.boot} draws.", "",
     "| candidate | group | F1 | ΔF1 [paired 95 %] | share err | Δ|share err| [paired 95 %] | MT V1 | MT TR (n) | verdict |", "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['label']} | {r['group']} | {r['F1']:.3f} | " + ("–" if r["name"] == "P1" else f"{r['dF1']:+.3f} [{r['dF1_ci'][0]:+.3f}, {r['dF1_ci'][1]:+.3f}]")
             + f" | {r['share_err']:+.3f} | " + ("–" if r["name"] == "P1" else f"{r['dAbsShare']:+.3f} [{r['dAbsShare_ci'][0]:+.3f}, {r['dAbsShare_ci'][1]:+.3f}]")
             + f" | {r['mostly_tracked']:.3f} | {r['tr_mostly_tracked']:.3f} ({res[r['name']]['tr_n']}) | {r.get('why', 'reference')} |")
(OUT / "summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
