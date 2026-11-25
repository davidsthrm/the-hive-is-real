"""Phase 4 step 3b: tracker x censoring grid on a val GT clip - stays, Level-3 scores, summary and slide visuals.

Run:  .venv/bin/python scripts/36b_tracker_grid.py                 stays + scores for every tracker run of the clip, then draw
      .venv/bin/python scripts/36b_tracker_grid.py --draw-only     only redraw from the saved score files
Input:  data/tracks/<clip span>/<detector>__<tracker>[__tag]/tracks.csv.gz   (scripts/32_track.py, any number of runs)
Output: data/tracks/.../stays__*.csv                                 two stay files per run (crowd rule on / off, scripts/33_stays.py)
        reports/phase4/level3/grid_<clip>/<clip>__<run>__<variant>.json/.md   Level-3 scores (scripts/36_eval_stays.py)
        reports/phase4/level3/grid_<clip>/summary.md                  one table, numbers only (safe for Git)
        reports/phase4/visuals/tracker_race.png, tracker_fragments.png  slide visuals, bee look of scripts/39 (git-ignored)

Three ways to treat the end of a track that just stops (not at the hive, the image side or the clip end):
- all_censored:   every such end is censored ("the bee stayed at least this long"), crowd rule on, D5 = censored
- crowd_censored: only ends next to a crowd (crowd rule k = 2, d = 40 px) are censored, the rest count as departures
- none_censored:  crowd rule off and D5 = ended: every track stop counts as the bee leaving
Only the Kaplan-Meier share reacts to this choice; matching, fragmentation, coverage, dwell error and F1 use durations only.

Why this way:
- One driver keeps the grid reproducible: every number on the slide comes from a saved score file, redrawing never rescores.
- The race chart puts the beekeeper's number (share of lingering stays) on the x axis and the truth as the finish line,
  so the censoring story and the tracker comparison are one picture (lecture S.16: method + results in one figure).
- Bootstrap intervals are over stays of one 30 s clip, so they are optimistic (evaluation plan); n is printed.
"""
import argparse
import json
import math
import numpy as np
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--clip", default="V1", help="val GT clip (default V1; test clips are refused)")
ap.add_argument("--span", default="V1_rec2123_seq063-065", help="track folder of the clip under data/tracks/")
ap.add_argument("--tau", type=float, default=10.0, help="lingering threshold in s (provisional, default 10)")
ap.add_argument("--draw-only", action="store_true", help="only redraw from the saved score files")
a = ap.parse_args()
if a.clip.upper().startswith("T"):
    sys.exit("Stopped: test clips are scored once, at the one-time test, not in a tuning grid")

PY = str(ROOT / ".venv/bin/python")
TR = ROOT / "data/tracks" / a.span
OUT = ROOT / "reports/phase4/level3" / f"grid_{a.clip}"
V = ROOT / "reports/phase4/visuals"
STAYS = {"on": ("stays__f0.25_g1_d40_k2_cd40_nc0.25_h25_b15.csv", []),
         "off": ("stays__f0.25_g1_d40_k999_cd40_nc0.25_h25_b15.csv", ["--crowd-k", "999"])}
VARIANTS = {"all_censored": ("on", "censored"), "crowd_censored": ("on", "ended"), "none_censored": ("off", "ended")}
LABEL = {"bytetrack_b1s": "ByteTrack", "bytetrack_b1s__strict": "ByteTrack strict", "ocsort_b1s": "OC-SORT",
         "ocsort_b1s__byte": "OC-SORT + low-score pass", "ocsort_b1s__strict": "OC-SORT strict", "botsort_b1s": "BoT-SORT",
         "botsort_b1s__strict": "BoT-SORT strict", "tracktrack_b1s": "TrackTrack", "tracktrack_b1s__rebind": "TrackTrack rebind"}

# ---------------------------------------------------------------- grid
if not a.draw_only:
    OUT.mkdir(parents=True, exist_ok=True)
    for t in sorted(p for p in TR.iterdir() if (p / "tracks.csv.gz").exists()):
        for csv, extra in STAYS.values():
            if not (t / csv).exists():
                subprocess.run([PY, "scripts/33_stays.py", "--tracks", str(t.relative_to(ROOT))] + extra, cwd=ROOT, check=True,
                               capture_output=True)
        for v, (st, d5) in VARIANTS.items():
            name = f"{a.clip}__{t.name.split('__', 1)[1]}__{v}"
            if (OUT / f"{name}.json").exists():
                continue
            r = subprocess.run([PY, "scripts/36_eval_stays.py", "--clip", a.clip, "--pred", str((t / STAYS[st][0]).relative_to(ROOT)),
                                "--d5", d5, "--tau", f"{a.tau:g}", "--out", str(OUT.relative_to(ROOT)), "--name", name],
                               cwd=ROOT, capture_output=True, text=True)
            if r.returncode:
                sys.exit(r.stderr[-2000:])
            print("scored", name)

# ---------------------------------------------------------------- summary
R = {}
for f in sorted(OUT.glob(f"{a.clip}__*.json")):
    run, v = f.stem.split("__", 1)[1].rsplit("__", 1)
    R.setdefault(run, {})[v] = json.loads(f.read_text())
runs = [r for r in LABEL if r in R] + sorted(r for r in R if r not in LABEL)
lab = lambda r: LABEL.get(r, r)
g0 = R[runs[0]]["all_censored"]
ci = lambda d, k: d["ci95"][k]
rows = ["| tracker | predicted stays | per GT stay | fragmentation median | mostly tracked | tIoU >= 0.5 | |dwell err| median s (n) "
        "| F1 lingering [95 %] | KM share: all censored [95 %] | crowd censored | none censored | KM events (all / none) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in runs:
    d, dc, dn = R[r]["all_censored"], R[r]["crowd_censored"], R[r]["none_censored"]
    km = lambda x: f"{x['km_share_pred']:.2f} [{ci(x, 'km_share_pred')[0]:.2f}, {ci(x, 'km_share_pred')[1]:.2f}]"
    rows.append(f"| {lab(r)} | {d['n_pred']} | {d['n_pred'] / d['n_gt']:.1f} | {d['fragmentation_median']:.0f} | {d['mostly_tracked']:.0%} "
                f"| {d['matched_tiou50'] / d['n_gt']:.0%} | {d['dwell_abs_err_median']:.2f} ({d['dwell_n']}) "
                f"| {d['F1']:.2f} [{ci(d, 'F1')[0]:.2f}, {ci(d, 'F1')[1]:.2f}] | {km(d)} | {km(dc)} | {km(dn)} "
                f"| {d.get('km_events_pred', '?')} / {dn.get('km_events_pred', '?')} |")
md = [f"# Tracker x censoring grid on {a.clip} (val, detector v1 = y26s_l12_n40_s0, tau {a.tau:g} s provisional)", "",
      f"GT: {g0['n_gt']} stays, {g0['gt_end_censored']} end-censored (mostly cut by the 30 s window); "
      f"true KM share S(tau) {g0['km_share_true']:.2f} [{ci(g0, 'km_share_true')[0]:.2f}, {ci(g0, 'km_share_true')[1]:.2f}] "
      f"on {g0.get('km_events_true', '?')} fully observed stays; naive true share {g0['share_true']:.2f}.",
      "Intervals: cluster bootstrap over stays of one 30 s clip (optimistic). Script: scripts/36b_tracker_grid.py.", ""] + rows
(OUT / "summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

# ---------------------------------------------------------------- visuals (bee look of scripts/39_detector_story.py)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mt
from matplotlib.patches import Circle, Ellipse, Rectangle, RegularPolygon

V.mkdir(parents=True, exist_ok=True)
B_SURF, B_INK, B_INK2, B_MUTED, B_GRID = "#fdfbf6", "#1f1a14", "#57514a", "#8a8984", "#ece6d9"
HONEY, BAND, SHADOW, COMB, BLUE = "#f5b700", "#fff1c2", "#ebe1cb", "#efe4c8", "#2a78d6"
VCOL = {"none_censored": B_MUTED, "crowd_censored": BLUE, "all_censored": HONEY}
VTXT = {"none_censored": "every lost track = bee left", "crowd_censored": "lost in a crowd = censored",
        "all_censored": "every lost track = censored"}
plt.rcParams.update({"figure.facecolor": B_SURF, "axes.facecolor": B_SURF, "savefig.facecolor": B_SURF, "text.color": B_INK,
                     "axes.labelcolor": B_INK2, "xtick.color": B_INK2, "ytick.color": B_INK2, "axes.edgecolor": B_MUTED,
                     "grid.color": B_GRID, "font.family": ["Avenir Next", "DejaVu Sans"], "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})


def hexm(ax, x, y, fc, size=230, ec=B_INK, lw=1.4, z=4):
    ax.scatter([x], [y], s=size, marker="h", c=[fc], edgecolors=ec, linewidths=lw, zorder=z)


def bg_comb(fig, r=0.32, reach=4.5):
    w, h = fig.get_size_inches()
    bg = fig.add_axes([0, 0, 1, 1], zorder=-1)
    bg.set_xlim(0, w); bg.set_ylim(0, h); bg.axis("off")
    dx, dy = math.sqrt(3) * r, 1.5 * r
    for j in range(-14, 14):
        for i in range(-24, 24):
            x, y = i * dx + (j % 2) * dx / 2, j * dy
            d = math.hypot(x, y)
            if d < reach:
                bg.add_patch(RegularPolygon((x, y), 6, radius=r * 0.96, fc="none", ec=COMB, lw=1.1, alpha=(1 - d / reach) ** 1.3))


def bee(ax, cx, cy, sc, ang=-90, z=6):
    """Top-down honey bee, flying in direction ang (deg); sc in data units of x (y stretched by the axes aspect)."""
    asp = (ax.get_ylim()[1] - ax.get_ylim()[0]) / (ax.get_xlim()[1] - ax.get_xlim()[0])
    bb = ax.get_window_extent(); asp *= bb.width / bb.height
    tr = mt.Affine2D().rotate_deg(ang).scale(sc, sc * asp).translate(cx, cy) + ax.transData
    add = lambda p, zz: (p.set_transform(tr), p.set_zorder(z + zz), ax.add_patch(p))
    abd = Ellipse((0, -0.24), 0.36, 0.58, fc=HONEY, ec=B_INK, lw=1.3); add(abd, 0)
    for yy in (-0.14, -0.28, -0.42):
        s = Rectangle((-0.2, yy - 0.035), 0.4, 0.07, fc=B_INK, lw=0); add(s, 1); s.set_clip_path(abd)
    for sd in (-1, 1):
        add(Ellipse((sd * 0.17, -0.05), 0.19, 0.42, angle=sd * 24, fc="#ffffff", ec=B_INK, lw=0.9, alpha=0.92), 2)
    add(Circle((0, 0.1), 0.13, fc=B_INK, lw=0), 3); add(Circle((0, 0.3), 0.085, fc=B_INK, lw=0), 3)


def save(fig, name):
    fig.savefig(V / f"{name}.png", dpi=250)
    plt.close(fig)
    print("wrote", (V / f"{name}.png").relative_to(ROOT))


# (1) the race: estimated share of lingering stays per tracker; the truth is the finish line
order = sorted(runs, key=lambda r: -abs(R[r]["all_censored"]["km_share_diff"]))   # best lane on top
true, (tlo, thi) = g0["km_share_true"], ci(g0, "km_share_true")
fig, ax = plt.subplots(figsize=(13, 5.6))
fig.subplots_adjust(left=0.2, right=0.76, top=0.86, bottom=0.14)
bg_comb(fig)
ax.axvspan(tlo, thi, color=BAND, zorder=0)
ax.axvline(true, color=B_INK, lw=2, ls=(0, (4, 2)), zorder=1)
ax.text(true - 0.012, len(order) - 0.45, f"truth (hand-clicked) {true:.2f}", ha="right", va="bottom", fontsize=10.5, color=B_INK,
        bbox=dict(fc=B_SURF, ec="none", pad=1.5), zorder=6)
for i, r in enumerate(order):
    xs = [R[r][v]["km_share_pred"] for v in ("none_censored", "crowd_censored", "all_censored")]
    ax.plot(xs, [i] * 3, color=B_INK2, lw=1.4, ls=(0, (1, 3)), zorder=2, dash_capstyle="round")
    lo, hi = ci(R[r]["all_censored"], "km_share_pred")
    ax.plot([lo, hi], [i, i], color=B_INK, lw=2.2, solid_capstyle="round", zorder=3)
    for v, x in zip(("none_censored", "crowd_censored"), xs):
        hexm(ax, x, i, VCOL[v], size=150)
    best = i == len(order) - 1
    hexm(ax, xs[2], i, B_INK if best else HONEY, size=300, ec=HONEY if best else B_INK, lw=2.4 if best else 1.4, z=5)
    d, (dlo, dhi) = R[r]["all_censored"]["km_share_diff"], ci(R[r]["all_censored"], "km_share_diff")
    ax.text(1.005, i, f"{d:+.2f}  [{dlo:+.2f}, {dhi:+.2f}]   {R[r]['all_censored']['km_events_pred']}", transform=ax.get_yaxis_transform(), va="center", fontsize=10,
            color=B_INK if best else B_INK2, weight="bold" if best else "normal")
ax.text(1.005, len(order) - 0.35, "error vs truth           ends\n(all censored)     seen", transform=ax.get_yaxis_transform(), va="bottom", fontsize=9.5,
        color=B_INK2)
ax.set_yticks(range(len(order)), [lab(r) for r in order])
for t in ax.get_yticklabels():
    t.set_weight("bold" if t.get_text() == lab(order[-1]) else "normal")
ax.set_ylim(-0.7, len(order) + 0.6); ax.set_xlim(0, 1.0)
ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
ax.set_xlabel(f"estimated share of lingering stays (> {a.tau:g} s, Kaplan-Meier)")
for k, v in enumerate(("none_censored", "crowd_censored", "all_censored")):
    ax.scatter([], [], s=150, marker="h", c=[VCOL[v]], edgecolors=B_INK, label=VTXT[v])
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=10, handletextpad=0.3)
fig.text(0.01, 0.01, f"V1 val, 30 s, {g0['n_gt']} hand-clicked stays; detector v1; bar = 95 % bootstrap interval over stays (one clip: "
         "optimistic). ends seen = fully observed predicted stays the estimate rests on.", fontsize=8.5, color=B_MUTED)
save(fig, "tracker_race")

# (2) fragments vs coverage: strict thresholds cut fragments, coverage stays flat
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
fig.subplots_adjust(left=0.2, right=0.97, top=0.88, bottom=0.14, wspace=0.08)
bg_comb(fig)
fam = sorted(runs, key=lambda r: R[r]["all_censored"]["n_pred"])
for ax, key, xl, ref in ((axs[0], "per", "predicted stays per hand-clicked stay (1 = perfect)", 1.0),
                         (axs[1], "mostly_tracked", "stays followed >= 80 % by one track (1 = perfect)", 1.0)):
    for i, r in enumerate(fam):
        d = R[r]["all_censored"]
        x = d["n_pred"] / d["n_gt"] if key == "per" else d["mostly_tracked"]
        ax.plot([0 if key == "per" else 0, x], [i, i], color=B_GRID, lw=6, solid_capstyle="round", zorder=1)
        hexm(ax, x, i, B_INK if i == 0 else HONEY, size=260, ec=HONEY if i == 0 else B_INK, lw=2.2 if i == 0 else 1.4)
        ax.text(x, i + 0.32, f"{x:.1f}" if key == "per" else f"{x:.0%}", ha="center", fontsize=9, color=B_INK2)
    ax.axvline(ref, color=B_INK, lw=1.6, ls=(0, (4, 2)))
    ax.set_xlabel(xl); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
axs[0].set_xlim(0, 12); axs[1].set_xlim(0, 1.05)
axs[0].set_yticks(range(len(fam)), [lab(r) for r in fam]); axs[0].set_ylim(-0.6, len(fam) - 0.2)
axs[0].text(0.98, 0.04, "strict thresholds:\n2-3x fewer fragments", transform=axs[0].transAxes, ha="right", fontsize=10, color=B_INK2)
axs[1].text(0.9, 0.04, "no tracker follows more\nthan a third of the bees", transform=axs[1].transAxes, ha="right", fontsize=10, color=B_INK2)
fig.text(0.01, 0.01, f"V1 val, 30 s, {g0['n_gt']} hand-clicked stays; detector v1.", fontsize=8.5, color=B_MUTED)
save(fig, "tracker_fragments")

# (3) the tracking ladder (21.11.): from the default tracker to the current best, against the ceilings and the goal
LAD = ROOT / "reports/phase4/level3/search_V1/ladder"
DIA = ROOT / "reports/phase4/level3/diagnosis/diagnosis.json"
if LAD.exists() and DIA.exists():
    J = lambda n: json.loads((LAD / f"{n}.json").read_text())
    steps = [("ByteTrack, default settings", J("1_bytetrack_defaults")),
             ("+ stricter confidence (0.6)", J("2_bytetrack06_thresholds")),
             ("+ tight stitching, never at the slit", J("3_bytetrack06_tight_stitching")),
             ("own centroid tracker + tight stitching", J("3_centroid8_tight_stitching"))]
    extra = sorted(LAD.glob("4_*.json"))                    # later steps (e.g. cut + stitch), if any
    LBL4 = {"4_bytetrack06_jumpcut_stitching": "ByteTrack + jump cut 6 px + stitching 12 px"}
    steps += [(LBL4.get(f.stem, f.stem[2:].replace("_", " ")), json.loads(f.read_text())) for f in extra]
    dia = json.loads(DIA.read_text())["runs"]
    any_ = [v["any_track_80pct"] for v in dia.values()]; orc = [v["oracle_pure_union_80pct"] for v in dia.values()]
    fig, ax = plt.subplots(figsize=(13, 5.6))
    fig.subplots_adjust(left=0.27, right=0.76, top=0.86, bottom=0.14)
    bg_comb(fig)
    ax.axvspan(min(orc), max(orc), color=BAND, zorder=0)
    ax.axvspan(min(any_), max(any_), color="#f6ead0", zorder=0)
    for x, lab_, col in ((0.75, "goal 75 %", B_INK), (0.90, "dream 90 %", B_INK2)):
        ax.axvline(x, color=col, lw=1.8, ls=(0, (4, 2)), zorder=1)
        ax.text(x - 0.008, len(steps) - 0.35, lab_, ha="right", va="bottom", fontsize=10.5, color=col,
                bbox=dict(fc=B_SURF, ec="none", pad=1.5), zorder=6)
    ax.text((min(orc) + max(orc)) / 2, -0.75, "perfect stitching\nof today's pieces", ha="center", va="top", fontsize=9, color=B_INK2)
    ax.text((min(any_) + max(any_)) / 2, -0.75, "some track is\non the bee", ha="center", va="top", fontsize=9, color=B_INK2,
            bbox=dict(fc="#f6ead0", ec="none", pad=1.5), zorder=6)
    for i, (lab_, d) in enumerate(steps):
        y = len(steps) - 1 - i
        x = d["mostly_tracked_tiou50"]
        best = lab_ == "+ tight stitching, never at the slit"   # the recommended pipeline P1 (balance incl. the share)
        ax.plot([0, x], [y, y], color=B_GRID, lw=7, solid_capstyle="round", zorder=1)
        hexm(ax, x, y, B_INK if best else HONEY, size=320, ec=HONEY if best else B_INK, lw=2.4 if best else 1.4, z=5)
        ax.text(x + 0.025, y, f"{x:.0%}", va="center", fontsize=11, weight="bold" if best else "normal", color=B_INK)
        f1, (flo, fhi) = d["F1"], d["ci95"]["F1"]
        ax.text(1.005, y, f"{f1:.2f} [{flo:.2f}, {fhi:.2f}]   {d['km_share_diff']:+.2f}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=10, color=B_INK2)
    ax.text(1.005, len(steps) - 0.35, "lingering F1        share\n(tau 10 s)            error", transform=ax.get_yaxis_transform(),
            va="bottom", fontsize=9.5, color=B_INK2)
    ax.set_yticks(range(len(steps)), [s[0] for s in steps][::-1])
    ax.set_xlim(0, 1.0); ax.set_ylim(-1.6, len(steps) + 0.4)
    ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("hand-clicked stays followed >= 80 % by one predicted stay (mostly tracked, not over-merged)")
    fig.text(0.01, 0.01, f"V1 val, 30 s, {steps[0][1]['n_gt']} hand-clicked stays; detector v1; bands from scripts/36d_track_diagnosis.py "
             "(oracle with the clicked paths); share error = predicted - true Kaplan-Meier share of stays > 10 s.", fontsize=8.5, color=B_MUTED)
    save(fig, "tracking_ladder")

# (4) the pipeline race (22.11., decision 83): candidates on V1, click-lag correction on (filled) vs off (outline)
RACE = ROOT / "reports/phase4/level3/search_V1/race"
if RACE.exists() and list(RACE.glob("*__lag15.json")):
    NAME = {"0_bytetrack_defaults": "ByteTrack, default settings", "1_P1": "P1: ByteTrack 0.6 + tight stitching",
            "2_P1_jumpcut": "P1 + jump cut 6 px", "3_P2": "P2: own centroid tracker + stitching", "4_P2_slitcut": "P2 + slit cut"}
    keys = sorted({f.stem.split("__")[0] for f in RACE.glob("*__lag15.json")})
    R_ = {k: {lag: json.loads((RACE / f"{k}__lag{lag}.json").read_text()) for lag in (0, 15)} for k in keys}
    order = sorted(keys, key=lambda k: R_[k][15]["mostly_tracked_tiou50"])
    fig, ax = plt.subplots(figsize=(13, 5.2))
    fig.subplots_adjust(left=0.25, right=0.74, top=0.86, bottom=0.14)
    bg_comb(fig)
    ax.axvline(0.75, color=B_INK, lw=2, ls=(0, (4, 2)))
    ax.text(0.742, len(order) - 0.45, "goal 75 %", ha="right", va="bottom", fontsize=10.5, bbox=dict(fc=B_SURF, ec="none", pad=1.5))
    for i, k in enumerate(order):
        x15, x0 = R_[k][15]["mostly_tracked_tiou50"], R_[k][0]["mostly_tracked_tiou50"]
        rec = k == "1_P1"
        ax.plot([0, 0.75], [i, i], color=B_GRID, lw=1.2, ls=(0, (1, 3)), zorder=1)
        ax.scatter([x0], [i], s=330, marker="h", facecolors="none", edgecolors=B_INK2, linewidths=1.4, zorder=4)
        hexm(ax, x15, i, B_INK if rec else HONEY, size=300, ec=HONEY if rec else B_INK, lw=2.4 if rec else 1.4, z=5)
        ax.text(max(x15, x0) + 0.025, i, f"{x15:.0%}", va="center", fontsize=11, weight="bold" if rec else "normal")
        d = R_[k][15]
        ax.text(1.005, i, f"{d['F1']:.2f} [{d['ci95']['F1'][0]:.2f}, {d['ci95']['F1'][1]:.2f}]    {d['km_share_diff']:+.2f}    {d['n_pred']:>5d}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=10, color=B_INK if rec else B_INK2,
                weight="bold" if rec else "normal")
    ax.text(1.005, len(order) - 0.45, "lingering F1          share     predicted\n(tau 10 s)               error     stays", transform=ax.get_yaxis_transform(),
            va="bottom", fontsize=9.5, color=B_INK2)
    ax.set_yticks(range(len(order)), [NAME.get(k, k) for k in order])
    for t in ax.get_yticklabels():
        t.set_weight("bold" if t.get_text() == NAME["1_P1"] else "normal")
    ax.set_xlim(0, 0.8); ax.set_ylim(-0.6, len(order) + 0.2)
    ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("hand-clicked stays followed >= 80 % by one predicted stay (mostly tracked, not over-merged)")
    ax.scatter([], [], s=150, marker="h", c=[HONEY], edgecolors=B_INK, label="click lag corrected (15 frames)")
    ax.scatter([], [], s=150, marker="h", facecolors="none", edgecolors=B_INK2, label="as clicked")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=10)
    fig.text(0.01, 0.01, f"V1 val, 30 s, {R_[keys[0]][15]['n_gt']} hand-clicked stays; detector v1; F1 with 95 % bootstrap interval over stays; "
             "share error = predicted - true Kaplan-Meier share of stays > 10 s (true 167 stays).", fontsize=8.5, color=B_MUTED)
    save(fig, "pipeline_race")

# (5) the journey (23.11.): every attempt in the order we made it, the flight path through the ones we kept
JRN = ROOT / "reports/phase4/level3/journey.json"
if JRN.exists():
    J_ = json.loads(JRN.read_text())
    M_ = J_["milestones"]; ce = J_["ceilings"]
    n = len(M_); xs = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(max(17, 1.05 * n + 1), 7))       # ~1 inch per attempt keeps the labels apart
    fig.subplots_adjust(left=0.04, right=0.99, top=0.9, bottom=0.25)
    bg_comb(fig)
    import textwrap
    TWO = {"ByteTrack, defaults": "ByteTrack,\ndefaults", "Fair scorer": "Fair\nscorer", "152 tracker settings": "152 tracker\nsettings",
           "Own mask tracker": "Own mask\ntracker", "Merge-aware tracker": "Merge-aware\ntracker", "Loose stitching": "Loose\nstitching",
           "Detector NMS 0.8 / 0.9 / none": "Detector NMS\n0.8 / 0.9 / none", "Tight stitching": "Tight\nstitching",
           "Own centroid tracker": "Own centroid\ntracker", "Cut and re-stitch": "Cut and\nre-stitch", "Two trackers agree": "Two trackers\nagree",
           "Learned identity": "Learned\nidentity", "Hidden-bee witness": "Hidden-bee\nwitness",
           "Forward x backward": "Forward x\nbackward", "Split merged masks": "Split merged\nmasks",
           "Flight speed rule": "Flight\nspeed rule", "Yes/no link answers": "Yes/no link\nanswers", "CoTracker3 motion": "CoTracker3\nmotion",
           "CoTracker3 point": "CoTracker3\npoint", "Hand-tracked links": "Hand-tracked\nlinks", "Clean-pair identity": "Clean-pair\nidentity"}
    ax.axhspan(*ce["perfect_stitching"], color=BAND, zorder=0)
    ax.axhspan(*ce["some_track_on_bee"], color="#f6ead0", zorder=0)
    ax.text(0.58, ce["perfect_stitching"][1] - 0.012, "perfect stitching of today's pieces", ha="left", va="top", fontsize=9.5, color=B_INK2)
    ax.text(0.58, ce["some_track_on_bee"][1] - 0.012, "some track is on the bee", ha="left", va="top", fontsize=9.5, color=B_INK2)
    ax.axhline(J_["goal"], color=B_INK, lw=1.8, ls=(0, (4, 2)), zorder=1)
    ax.text(0.58, J_["goal"] - 0.012, "goal 75 %", fontsize=10.5, color=B_INK, va="top")
    keep = [i for i, m in enumerate(M_) if m["kind"] in ("path", "best")]
    ib = next(i for i, m in enumerate(M_) if m["kind"] == "best")
    ax.plot(xs[keep], [M_[i]["value"] for i in keep], color=B_INK2, lw=1.8, ls=(0, (1, 2.5)), dash_capstyle="round", zorder=2)
    ax.plot([xs[ib], n + 0.3], [M_[ib]["value"]] * 2, color=B_INK, lw=1.2, ls=(0, (6, 3)), zorder=1)
    ax.text(n + 0.3, M_[ib]["value"] + 0.008, "P1 level", ha="right", va="bottom", fontsize=9, color=B_INK)
    for i, m in enumerate(M_):
        x, y = xs[i], m["value"]
        if m["kind"] == "best":
            hexm(ax, x, y, B_INK, size=520, ec=HONEY, lw=3, z=6)
        elif m["kind"] == "path":
            hexm(ax, x, y, HONEY, size=420, z=5)
        elif m["kind"] == "dead":
            hexm(ax, x, y, "#c9c4ba", size=380, ec=B_MUTED, lw=1.2, z=5)
        else:
            ax.scatter([x], [y], s=420, marker="h", facecolors=B_SURF, edgecolors=HONEY, linewidths=2.6, zorder=5)
        below = m["kind"] == "dead" and y < M_[ib]["value"] - 0.02 and i > ib     # keep the label off the P1 line
        ax.text(x, y - 0.045 if below else y + 0.045, f"{y:.0%}", ha="center", va="top" if below else "bottom",
                fontsize=11 if m["kind"] == "best" else 10,
                weight="bold" if m["kind"] == "best" else "normal", color=B_INK)
        if "share" in m and m["kind"] in ("best", "side"):
            ax.text(x, y - 0.05, f"share {m['share']:+.2f}", ha="center", va="top", fontsize=8.5,
                    color=B_INK if m["kind"] == "best" else "#b4541f")
        ax.text(x, -0.04, TWO.get(m["step"], m["step"]), transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9.5, weight="bold" if m["kind"] == "best" else "normal", color=B_INK, linespacing=1.15)
        ax.text(x, -0.15, textwrap.fill(m["note"], 15), transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8,
                color=B_MUTED, linespacing=1.15)
    fig.canvas.draw()
    bee(ax, xs[ib] + 0.32, M_[ib]["value"] + 0.13, 0.32, ang=-35, z=8)
    for lab_, kw in (("kept", dict(c=[HONEY], edgecolors=B_INK)), ("dead end", dict(c=["#c9c4ba"], edgecolors=B_MUTED)),
                     ("side path: more bees, wrong share", dict(facecolors=B_SURF, edgecolors=HONEY, linewidths=2))):
        ax.scatter([], [], s=150, marker="h", label=lab_, **kw)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=10)
    ax.set_xlim(0.5, n + 0.5); ax.set_ylim(0, 1.0); ax.set_xticks([])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.set_ylabel("bees followed through >= 80 % of their stay")
    ax.spines["bottom"].set_visible(False)
    fig.text(0.01, 0.01, "V1 val, 30 s, 167 hand-clicked stays, detector v1; attempts 21.-25.11. in the order made; share = error of the predicted "
             "share of stays > 10 s (scorer of 23.11.). Literature (other metric, inside the hive, trained identity): Bozek et al. 2021, ~79 % of trajectories over 5 min.",
             fontsize=8.3, color=B_MUTED)
    save(fig, "tracking_journey")

# (6) the distilled journey (23.11.): one number line for a small slide space
if JRN.exists():
    J_ = json.loads(JRN.read_text()); M_ = J_["milestones"]; ce = J_["ceilings"]
    kept = [m for m in M_ if m["kind"] in ("path", "best")]
    kept = [kept[1], kept[2], kept[-1]]                         # defaults under the fair scorer, best settings, P1
    other = [m["value"] for m in M_ if m["kind"] in ("dead", "side")]
    fig, ax = plt.subplots(figsize=(8, 2.9))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.95, bottom=0.2)
    ax.axvspan(*ce["some_track_on_bee"], color="#f6ead0", zorder=0)
    ax.text(np.mean(ce["some_track_on_bee"]), 0.62, "some track\nis on the bee", ha="center", va="center", fontsize=8.5, color=B_INK2)
    ax.axvline(J_["goal"], color=B_INK, lw=1.8, ls=(0, (4, 2)), zorder=1)
    ax.text(J_["goal"] - 0.01, 0.62, "goal\n75 %", ha="right", va="center", fontsize=9, color=B_INK)
    ax.plot([0, 1], [0, 0], color=B_GRID, lw=6, solid_capstyle="round", zorder=1)
    rng = np.random.default_rng(0)
    ax.scatter(other, rng.uniform(-0.18, -0.08, len(other)), s=28, marker="h", c="#c9c4ba", edgecolors=B_MUTED, linewidths=0.6, zorder=2)
    ax.text(max(other) + 0.015, -0.13, f"{len(other)} other attempts", ha="left", va="center", fontsize=8.5, color=B_MUTED)
    xk = [m["value"] for m in kept]
    ax.plot(xk, [0] * 3, color=B_INK2, lw=1.6, ls=(0, (1, 2.2)), dash_capstyle="round", zorder=3)
    labels = ["ByteTrack\ndefaults", "best of 152\ntracker settings", "+ tight\nstitching"]
    for i, (m, lab_) in enumerate(zip(kept, labels)):
        last = i == 2
        hexm(ax, m["value"], 0, B_INK if last else HONEY, size=360 if last else 260, ec=HONEY if last else B_INK, lw=2.6 if last else 1.4, z=5)
        below = i == 1                                          # the middle step is labelled under the line
        ax.text(m["value"], -0.22 if below else 0.2, f"{m['value']:.0%}", ha="center", va="top" if below else "bottom",
                fontsize=11 if last else 9.5, weight="bold" if last else "normal")
        ax.text(m["value"], -0.42 if below else 0.5, lab_, ha="center", va="top" if below else "bottom", fontsize=8.3,
                color=B_INK if last else B_INK2, linespacing=1.1, weight="bold" if last else "normal")
    ax.set_xlim(0, 1); ax.set_ylim(-0.85, 1.05); ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.grid(False); ax.tick_params(axis="x", length=0)
    fig.text(0.03, 0.04, "Bees followed through >= 80 % of their stay (V1 val, 167 hand-clicked stays).", fontsize=7.5, color=B_MUTED)
    save(fig, "tracking_journey_compact")
