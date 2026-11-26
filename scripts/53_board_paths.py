"""Phase 6: where on the board do bees stay? Paths of passing vs. lingering stays over the landing board, 2123 vs. 2125.

Run:  .venv/bin/python scripts/53_board_paths.py --final-test                  numbers + report figure
      .venv/bin/python scripts/53_board_paths.py --final-test --visuals        plus the slide visual
      ... --no-detections                                                      skip the detection-density map (faster)
      ... --lost-ended                                                         sensitivity: a 'lost' end counts as flown off
                                                                               (observed), as in the test's lost = ended variant
Input:  the frozen P1 stays of the whole recordings (data/tracks/rec2123_seq015-089/, rec2125_seq000-020/, file names from
        scripts/33_stays.py --print-tag, as in 50_share.py), tau and the shortest counted stay from the freeze manifest,
        config/roi.json, and (map of all detections) the detection cache data/detections/<detector>/.
Output: reports/share/board_paths_final[_lost_ended]/summary.md, summary.json, board_paths.png (report, English); --visuals:
        reports/slides/board_paths.png (slide style, German). Only coordinates are drawn, on the ROI outline: no dataset
        pixels in any output.

What is measured (open question "where on the board do bees stay?", decision 102). Place and time only, no behaviour
labels (scope):
- classes, the same rules as the demo counter card (51_render_v2.py --counter): passing = start and end seen, longer
  than t0 (0.25 s, flicker) and not longer than tau; lingering = reached tau (a '≥' stay by its lower bound, either end
  may be censored). A censored stay that ends before tau is unknown and left out (its dwell share is reported).
  A take-off ends a stay as 'flew_off' (observed) in the stay protocol (decision 74), but the frozen P1 pipeline has the
  take-off rule off (--fly-speed, decision 87: it found 1-3 of 8 take-offs on V1), so a predicted take-off ends as
  'lost' (censored, decision 83) unless the track crosses the ROI line ('left_board'). --lost-ended counts 'lost' as flown
  off, which lets landed-and-left foragers into 'passing' (and also every bee the tracker simply loses).
- dwell-weighted positions: a stay's path has a point every 10 frames; each point weighs the time until the next one, so
  the maps show where time is spent, not where bees are seen once. 2125 seq 000 frames 0-600 (camera set-up) are left out.
- slit band = within --hive-px of the ROI's top edge, the band in which 33_stays.py calls an end 'entered_hive' (25 px in
  2123, 37.5 px in 2125 with the bee scale; read from the stays file name). The headline number per recording: the share
  of each class's dwell time inside the slit band, and lingering minus passing; depth on the board is normalised per x
  (0 = slit edge, 1 = front edge) so the two boards compare.
- where stays begin and end (start_type / end_type of 33_stays.py): from the hive, out of a crowd, landed (appeared), ...
- 95 % intervals: cluster bootstrap over sequences (a stay belongs to the sequence it starts in); n stays with every number.
- map of all detections (operating confidence of the freeze, centroid inside the ROI, every 10th frame): needs no
  tracking, so the 44 % tracking ceiling does not shape it; it is the check for the stay maps.
Caveats (also in summary.md): a long stay cut into pieces in a crowd yields short pieces that are neither passing (start
or end censored) nor lingering, so crowds are under-represented in both stay maps; read the detection map next to them.
Hot spots are places, not behaviours (no guarding, fanning etc. is claimed).
"""
import argparse
import csv
import gzip
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEQ_FRAMES = 1800
P1_NAME = "y26s_l12_n40_s0__bytetrack_b1s__P1"
STAY_ARGS = ["--relink-mode", "global", "--relink-gap-s", "1", "--relink-dist", "20", "--relink-overlap-s", "0",
             "--relink-hive", "0", "--bee-scale"]          # P1, as in 50_share.py
RUNS = [(2123, list(range(15, 90))), (2125, list(range(0, 21)))]
DEPTH_BINS = 20

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--final-test", action="store_true", help="required: whole 2123 + 2125 incl. test sequences (after the test)")
ap.add_argument("--pipeline", default=P1_NAME, help=f"tracking run name (default {P1_NAME})")
ap.add_argument("--boot", type=int, default=1000, help="cluster-bootstrap resamples (default 1000)")
ap.add_argument("--seed", type=int, default=0, help="seed for the bootstrap and the drawn path sample (default 0)")
ap.add_argument("--paths", type=int, default=150, help="paths drawn per class and recording in the figures (default 150)")
ap.add_argument("--det-step", type=int, default=10, help="map of all detections: every n-th frame (default 10)")
ap.add_argument("--no-detections", action="store_true", help="skip the map of all detections")
ap.add_argument("--lost-ended", action="store_true", help="sensitivity: a 'lost' end counts as flown off (observed end)")
ap.add_argument("--visuals", action="store_true", help="also the slide visual reports/slides/board_paths.png")
a = ap.parse_args()
rel = lambda p: str(p.relative_to(ROOT)) if p.resolve().is_relative_to(ROOT) else str(p)
if not a.final_test:
    sys.exit("Stopped: the whole recordings include test sequences; run with --final-test (after the one-time test)")
from tuersteher import testgate  # noqa: E402
testgate.require("53_board_paths.py", "board positions of stays, whole 2123 + 2125")
man = json.loads(testgate.MANIFEST.read_text())
TAU, T0 = man["tau"]["value"], man["stays"]["min_stay_s"]
OP_CONF = man["detector"]["operating_conf"]                      # frozen operating confidence of detector v1 (from val)
ROI = {int(k): np.array(v["polygon"], float) for k, v in json.loads((ROOT / "config/roi.json").read_text())["recordings"].items()}


def edges(rec, x):
    """y of the ROI's top (slit) and bottom (front) edge at x: polygon = TL, TR, BR, BL."""
    P = ROI[rec]
    f = np.clip(x / (P[1, 0] - P[0, 0]), 0, 1)
    return P[0, 1] + f * (P[1, 1] - P[0, 1]), P[3, 1] + f * (P[2, 1] - P[3, 1])


def stays_file(d):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/33_stays.py"), "--tracks", str(d), *STAY_ARGS, "--print-tag"],
                       cwd=ROOT, capture_output=True, text=True)
    return d / r.stdout.strip() if r.returncode == 0 else None


data = {}
for rec, seqs in RUNS:
    d = ROOT / "data/tracks" / f"rec{rec}_seq{seqs[0]:03d}-{seqs[-1]:03d}" / a.pipeline
    f = stays_file(d) if (d / "meta.json").exists() else None
    if f is None or not f.exists():
        sys.exit(f"Stopped: stays missing for rec {rec} ({rel(d)}); make them as in scripts/50_share.py --final-test")
    meta = json.loads((d / "meta.json").read_text())
    fps = meta["fps"]
    hive_px = float(re.search(r"_h([\d.]+)_", f.name).group(1))
    tau_f = int(np.floor(TAU * fps))
    xs, ys, ws, cls_, clu = [], [], [], [], []                    # one row per dwell-weighted path point
    stays, n_skip = [], 0
    with open(f, newline="") as fh:
        for r in csv.DictReader(fh):
            s_, e_ = int(r["start_frame"]), int(r["end_frame"])
            sc, ec = r["start_censored"] == "1", r["end_censored"] == "1" and not (a.lost_ended and r["end_type"] == "lost")
            seq_i = s_ // SEQ_FRAMES
            if rec == 2125 and seqs[seq_i] == 0 and s_ % SEQ_FRAMES < 600:     # camera set-up (split_v1)
                n_skip += 1; continue
            dur = (e_ - s_ + 1) / fps
            c = 1 if e_ >= s_ + tau_f else 0 if (not sc and not ec and dur > T0) else 2 if dur > T0 else -1
            if c < 0:                                              # flicker-length pieces: not stays (frozen t0)
                continue
            pts = np.array([[int(v) for v in w.split(":")] for w in r["path"].split(";") if w], float)
            w_ = np.diff(np.r_[pts[:, 0], pts[-1, 0] + 1]) / fps    # time until the next path point
            xs.append(pts[:, 1]); ys.append(pts[:, 2]); ws.append(w_)
            cls_.append(np.full(len(pts), c, np.int8)); clu.append(np.full(len(pts), seq_i, np.int16))
            stays.append(dict(c=c, k=seq_i, st=r["start_type"], et=r["end_type"], pts=pts[:, 1:]))
    X, Y, Wt = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
    top, bot = edges(rec, X)
    data[rec] = dict(fps=fps, hive_px=hive_px, X=X, Y=Y, W=Wt, C=np.concatenate(cls_), K=np.concatenate(clu),
                     depth=np.clip((Y - top) / (bot - top), 0, 1), slit=(Y - top) <= hive_px, stays=stays,
                     n_seq=len(seqs), seqs=seqs, det_dir=ROOT / meta["detections"], n_skip=n_skip)
    print(f"rec {rec}: {len(stays)} stays (passing {sum(s['c'] == 0 for s in stays)}, lingering "
          f"{sum(s['c'] == 1 for s in stays)}, unknown {sum(s['c'] == 2 for s in stays)}), {len(X)} path points")

# ---------------- numbers: slit share and depth per class, cluster bootstrap over sequences ----------------
rng = np.random.default_rng(a.seed)
NAMES = {0: "passing", 1: "lingering", 2: "unknown"}


res = {}
for rec, D in data.items():
    n_k = D["n_seq"]
    T = np.zeros((3, n_k)); S = np.zeros((3, n_k)); H = np.zeros((3, n_k, DEPTH_BINS)); HF = np.zeros((3, n_k, 100))
    b = np.minimum((D["depth"] * DEPTH_BINS).astype(int), DEPTH_BINS - 1)
    bf = np.minimum((D["depth"] * 100).astype(int), 99)          # fine bins for the median depth and its interval
    for c in range(3):
        m = D["C"] == c
        T[c] = np.bincount(D["K"][m], D["W"][m], n_k)
        S[c] = np.bincount(D["K"][m], D["W"][m] * D["slit"][m], n_k)
        np.add.at(H[c], (D["K"][m], b[m]), D["W"][m])
        np.add.at(HF[c], (D["K"][m], bf[m]), D["W"][m])
    boot = rng.multinomial(n_k, np.full(n_k, 1 / n_k), a.boot).astype(float)   # resampled sequence counts
    R = {"tau_s": TAU, "t0_s": T0, "hive_px": D["hive_px"], "sequences": n_k, "boot": a.boot, "classes": {}}
    sh_b = {}
    for c in range(3):
        m = D["C"] == c
        sh = S[c].sum() / T[c].sum()
        sh_b[c] = (boot @ S[c]) / (boot @ T[c])
        prof = H[c].sum(0) / T[c].sum()
        prof_b = (boot @ H[c]) / (boot @ T[c])[:, None]
        cum_b = np.cumsum(boot @ HF[c], axis=1)
        med_b = (np.argmax(cum_b >= cum_b[:, -1:] / 2, axis=1) + 0.5) / 100
        n_c = sum(s["c"] == c for s in D["stays"])
        R["classes"][NAMES[c]] = dict(
            n_stays=n_c, dwell_h=float(T[c].sum() / 3600), dwell_share_of_all=float(T[c].sum() / T.sum()),
            slit_share=float(sh), slit_share_ci=[float(v) for v in np.nanpercentile(sh_b[c], [2.5, 97.5])],
            depth_median=float((np.argmax(np.cumsum(HF[c].sum(0)) >= HF[c].sum() / 2) + 0.5) / 100),   # same bins as its interval
            depth_median_ci=[float(v) for v in np.percentile(med_b, [2.5, 97.5])],
            depth_profile=[float(v) for v in prof],
            depth_profile_ci=[[float(v) for v in np.nanpercentile(prof_b, q, axis=0)] for q in (2.5, 97.5)],
            slit_to_slit=sum(s["c"] == c and s["st"] == "from_hive" and s["et"] == "entered_hive" for s in D["stays"]),
            start_types={k: v for k, v in Counter(s["st"] for s in D["stays"] if s["c"] == c).most_common()},
            end_types={k: v for k, v in Counter(s["et"] for s in D["stays"] if s["c"] == c).most_common()})
    dif = sh_b[1] - sh_b[0]
    R["slit_share_lingering_minus_passing"] = float(R["classes"]["lingering"]["slit_share"] - R["classes"]["passing"]["slit_share"])
    R["slit_share_lingering_minus_passing_ci"] = [float(v) for v in np.nanpercentile(dif, [2.5, 97.5])]
    R["slit_band_area_share"] = float(np.mean(D["hive_px"] / (np.subtract(*edges(rec, np.arange(1080))[::-1]))))
    res[rec] = R

# ---------------- map of all detections (tracking-free check) ----------------
BIN = 20
if not a.no_detections:
    for rec, D in data.items():
        P = ROI[rec]
        from matplotlib.path import Path as MPath
        inside = MPath(P).contains_points
        xs_, ys_ = [], []
        for s in D["seqs"]:
            with gzip.open(D["det_dir"] / f"rec{rec}_seq{s:03d}.jsonl.gz", "rt") as fh:
                for i, line in enumerate(fh):
                    if i % a.det_step:
                        continue
                    dd = json.loads(line)
                    if rec == 2125 and s == 0 and dd["f"] < 600:
                        continue
                    v = np.array([[q[6], q[7]] for q in dd["dets"] if q[4] >= OP_CONF], float).reshape(-1, 2)
                    v = v[inside(v)] if len(v) else v
                    xs_.append(v[:, 0]); ys_.append(v[:, 1])
        D["det_xy"] = (np.concatenate(xs_), np.concatenate(ys_))
        top, bot = edges(rec, D["det_xy"][0])
        res[rec]["detections"] = dict(n=int(len(D["det_xy"][0])), every_nth_frame=a.det_step, operating_conf=OP_CONF,
                                      slit_share=float(np.mean((D["det_xy"][1] - top) <= D["hive_px"])))
        print(f"rec {rec}: {len(D['det_xy'][0])} detections on the board (every {a.det_step}th frame)")

OUT = ROOT / ("reports/share/board_paths_final" + ("_lost_ended" if a.lost_ended else "")); OUT.mkdir(parents=True, exist_ok=True)
(OUT / "summary.json").write_text(json.dumps({"date": datetime.now().isoformat(timespec="seconds"), "script": "scripts/53_board_paths.py",
                                              "pipeline": a.pipeline, "seed": a.seed, "recordings": {str(k): v for k, v in res.items()}}, indent=1))
pc = lambda v: f"{v * 100:.0f} %"
L = ["# Where on the board do bees stay? (whole recordings, frozen P1, tau %g s)" % TAU, "",
     f"`scripts/53_board_paths.py --final-test`, {datetime.now():%d.%m.%Y}. Dwell-weighted path points; slit band = the "
     "pipeline's `--hive-px` from the ROI's top edge; 95 % cluster bootstrap over sequences "
     f"(B {a.boot}, seed {a.seed}). Classes as on the demo counter card: passing = start and end seen, {T0:g} s < t <= tau; "
     "lingering = reached tau ('≥' stays included); unknown = censored and shorter than tau.", "",
     "| recording | class | n stays | dwell (h) | share of all dwell | median depth (0 slit, 1 front) [95 %] | in slit band [95 %] | out of and back into the hive |",
     "|---|---|---|---|---|---|---|"]
for rec, R in res.items():
    for nm, c in R["classes"].items():
        lo, hi = c["slit_share_ci"]
        dl, dh = c["depth_median_ci"]
        L.append(f"| {rec} | {nm} | {c['n_stays']} | {c['dwell_h']:.1f} | {pc(c['dwell_share_of_all'])} | "
                 f"{c['depth_median']:.2f} [{dl:.2f}, {dh:.2f}] | {pc(c['slit_share'])} [{pc(lo)}, {pc(hi)}] | "
                 f"{c['slit_to_slit']} ({pc(c['slit_to_slit'] / max(c['n_stays'], 1))}) |")
L += ["", "Lingering minus passing, share of dwell time in the slit band:"]
for rec, R in res.items():
    lo, hi = R["slit_share_lingering_minus_passing_ci"]
    det = R.get("detections")
    L.append(f"- {rec}: {R['slit_share_lingering_minus_passing'] * 100:+.0f} points [{lo * 100:+.0f}, {hi * 100:+.0f}] "
             f"(slit band = {R['hive_px']:g} px = {pc(R['slit_band_area_share'])} of the board depth"
             + (f"; all detections: {pc(det['slit_share'])} in the band, n {det['n']}" if det else "") + ")")
L += ["", "Where stays begin and end (counts):"]
for rec, R in res.items():
    for nm in ("passing", "lingering"):
        c = R["classes"][nm]
        L.append(f"- {rec} {nm}: start {', '.join(f'{k} {v}' for k, v in c['start_types'].items())}; "
                 f"end {', '.join(f'{k} {v}' for k, v in c['end_types'].items())}")
READ = ("How to read 'passing' (selection effect): a passing stay needs an observed end. By the stay protocol a take-off "
        "is one ('flew_off', decision 74), but the frozen pipeline cannot see take-offs (--fly-speed off, decision 87), so "
        "a predicted take-off ends as 'lost' (censored, decision 83) unless the track crosses the ROI line ('left_board'). ")
if a.lost_ended:
    READ += ("Here 'lost' counts as flown off (--lost-ended): landed-and-left foragers enter 'passing', but so does every "
             "bee the tracker simply loses, so this is the upper bound of the passing class.")
else:
    READ += ("So foragers that land and fly off again rarely reach this class (see --lost-ended); what remains is mostly "
             "bees that come out of the slit and go straight back in (column 'out of and back into the hive'), and the "
             "passing map shows the entrance row largely by construction.")
READ += (" The robust statements are the lingering map (most of all dwell time) and the tracking-free map of all "
         "detections. The slit band (the pipeline's --hive-px) cuts through the entrance row in 2123, so its shares depend "
         "on the band width; the median depth needs no threshold.")
L += ["", READ,
      "", "Caveats: a long stay cut into pieces in a crowd leaves pieces that are neither passing nor lingering (unknown), "
      "so crowds are under-represented in both stay maps; the map of all detections needs no tracking and is the check. "
      "Places, not behaviours. 2125 is one unseen setup and 80 % of its arrivals end censored."]
(OUT / "summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L[5:]))

# ---------------- figures: coordinates only, on the ROI outline ----------------
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from tuersteher import style as st_  # noqa: E402  (design system: tokens only through style.py)
ramp = lambda tok: LinearSegmentedColormap.from_list(tok, [st_.C["paper"], st_.C[tok]])
CMAP = {0: ramp("pass"), 1: ramp("linger"), "det": ramp("ink-2")}
recs = list(data)


def board(ax, rec, pad=12):
    P = ROI[rec]
    ax.fill(P[:, 0], P[:, 1], color=st_.C["paper-2"], zorder=0, lw=0)
    ax.plot(*np.r_[P, P[:1]].T, color=st_.C["muted"], lw=st_.HAIR_PT, zorder=3)
    xx = np.array([0, 1079.0]); tp, _ = edges(rec, xx)
    ax.plot(xx, tp + data[rec]["hive_px"], color=st_.C["ink-2"], lw=st_.HAIR_PT, ls=(0, (4, 3)), zorder=3)
    ax.set_xlim(-pad, 1080 + pad); ax.set_ylim(P[:, 1].max() + pad, P[:, 1].min() - pad)
    ax.set_aspect("equal"); ax.axis("off")


def density(ax, rec, x, y, w, cmap):
    P = ROI[rec]
    H, xe, ye = np.histogram2d(x, y, bins=[np.arange(0, 1081, BIN), np.arange(P[:, 1].min() - BIN, P[:, 1].max() + BIN, BIN)], weights=w)
    H = H / H.sum()
    ax.imshow(np.ma.masked_equal(H.T, 0), extent=[xe[0], xe[-1], ye[-1], ye[0]], cmap=cmap, vmin=0,
              vmax=np.percentile(H[H > 0], 99), interpolation="nearest", zorder=1)


def paths(ax, rec, c, n, lw):
    S = [s for s in data[rec]["stays"] if s["c"] == c]
    for i in rng.choice(len(S), min(n, len(S)), replace=False):
        ax.plot(*S[i]["pts"].T, color=st_.C["pass" if c == 0 else "linger"], lw=lw, alpha=0.55, zorder=2,
                solid_capstyle="round")


st_.use("report")
rows = ["paths", 0, 1] + ([] if a.no_detections else ["det"])
fig, axs = plt.subplots(len(rows) + 1, len(recs), figsize=(13, 2.3 * len(rows) + 3), squeeze=False,
                        gridspec_kw=dict(height_ratios=[1] * len(rows) + [1.6]))
for j, rec in enumerate(recs):
    D = data[rec]
    for i, what in enumerate(rows):
        ax = axs[i, j]; board(ax, rec)
        if what == "paths":
            paths(ax, rec, 0, a.paths, 0.8); paths(ax, rec, 1, a.paths, 0.8)
            ax.set_title(f"recording {rec}: {a.paths} random paths per class (sage passing, violet lingering)")
        elif what == "det":
            density(ax, rec, *D["det_xy"], None, CMAP["det"])
            ax.set_title(f"all detections (no tracking), n {res[rec]['detections']['n']:,}".replace(",", " "))
        else:
            m = D["C"] == what
            density(ax, rec, D["X"][m], D["Y"][m], D["W"][m], CMAP[what])
            c = res[rec]["classes"][NAMES[what]]
            ax.set_title(f"{NAMES[what]}: dwell time, n {c['n_stays']} stays, {pc(c['slit_share'])} in the slit band (dashed)")
    ax = axs[-1, j]
    mids = (np.arange(DEPTH_BINS) + 0.5) / DEPTH_BINS
    for c, tok in ((0, "pass"), (1, "linger")):
        cc = res[rec]["classes"][NAMES[c]]
        ax.fill_between(mids, *cc["depth_profile_ci"], color=st_.C[tok], alpha=0.25, lw=0, step="mid")
        ax.step(mids, cc["depth_profile"], where="mid", color=st_.C[tok], label=f"{NAMES[c]} (n {cc['n_stays']})")
    ax.axvspan(0, res[rec]["slit_band_area_share"], color=st_.C["rule"], zorder=0)
    ax.set_xlim(0, 1); ax.set_xlabel("depth on the board (0 = slit edge, 1 = front edge)")
    ax.set_ylabel("share of dwell time" if j == 0 else ""); ax.legend(loc="upper right")
    ax.set_title(f"{rec}: where the time is spent, 95 % band = bootstrap over sequences")
fig.tight_layout(); fig.savefig(OUT / "board_paths.png"); plt.close(fig)
print("wrote", rel(OUT))

if a.visuals:   # slide style (body size 19.9 x 10.2 cm): per recording the board left at its true proportions, the number right
    st_.use("slide")
    VIS = ROOT / "reports/slides"; VIS.mkdir(parents=True, exist_ok=True)
    W_, H_ = st_.BODY_CM
    fig = plt.figure(figsize=st_.cm(W_, H_))
    BW, X0, GAP, FOOT = 12.6, 0.2, 0.9, 1.3                       # board width, left edge, gap, footer height (cm)
    hs = {r: BW * (np.ptp(ROI[r][:, 1]) + 24) / (1080 + 24) for r in recs}
    y = H_ - 0.4
    for rec in recs:
        y -= hs[rec]
        ax = fig.add_axes([X0 / W_, y / H_, BW / W_, hs[rec] / H_]); D = data[rec]; board(ax, rec)
        m = D["C"] == 1
        density(ax, rec, D["X"][m], D["Y"][m], D["W"][m], CMAP[1])
        paths(ax, rec, 0, a.paths, 0.9)
        cl = res[rec]["classes"]["lingering"]; dl, dh = cl["depth_median_ci"]
        tx, ty = (X0 + BW + 0.6) / W_, (y + hs[rec]) / H_
        fig.text(tx, ty, f"Aufnahme {rec}", ha="left", va="top", color=st_.INK, fontweight=600)
        fig.text(tx, ty - 0.75 / H_, f"Verweilzeit im Median\nbei {st_.de(cl['depth_median'], 2)} der Tiefe\n"
                 f"[{st_.de(dl, 2)}\u2013{st_.de(dh, 2)}], n = {cl['n_stays']}",
                 ha="left", va="top", color=st_.LINGER, fontsize=13, linespacing=1.3)
        y -= GAP
    fig.text(X0 / W_, 0.15 / H_, "Violett: Verweilzeit verweilender Aufenthalte; Salbei: Wege passierender (Stichprobe); "
             "gestrichelt: Flugloch-Band.\nTiefe 0 = Flugloch, 1 = Vorderkante. Orte, kein Verhalten; 95 %-Intervall: "
             "Bootstrap über Sequenzen", color=st_.INK_2, ha="left", va="bottom", fontsize=10, linespacing=1.3)
    fig.savefig(VIS / "board_paths.png", transparent=True); plt.close(fig)
    print("visual:", rel(VIS / "board_paths.png"))
