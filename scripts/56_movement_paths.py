"""Phase 6, descriptive: how bees move during a stay - path length, straightness, speed, time spent still, depth - for
passing vs. lingering stays, from the hand-clicked paths (no tracking errors in them).

Run:  .venv/bin/python scripts/56_movement_paths.py               tables + report figure
      .venv/bin/python scripts/56_movement_paths.py --visuals      plus the slide visual (German, design system)
Input:  data/ground_truth/stays_V1_rec2123_seq063-065.csv (val, followed beyond 30 s) and stays_TR01/02/03_*.csv (train
        windows of 10 s, bees on the board at the start); hand paths = start, waypoints (clicked while following, about
        every 10 frames), end; config/roi.json (2123 board). 2123 only; no test answers (T1/T3) are read.
Output: reports/share/movement_paths/movement_paths.{md,json} (numbers only), movement_paths.png (report);
        --visuals: reports/slides/movement_paths.png (slide style: every hand path on the board, passing vs. lingering)

Why the hand paths and not the tracker's: on V1 27 % of all bee-frames carry another bee's identity
(docs/results/tracking_failures.md), so predicted paths contain jumps between bees; the hand paths follow one bee.
Scope (project scope, David 27.11.): descriptive numbers of HOW FAR and HOW FAST, no movement types, no behaviour labels.
Classes (as scripts/53_board_paths.py): passing = start and end seen and 0.25 s < t <= tau (12 s, frozen); lingering =
seen longer than tau (censored ones included: at least that long); unknown = censored and shorter than tau.
Measures per stay (2123: 1 bee length = 40 px, config/roi.json bee scale): path length and net displacement in bee
lengths; straightness = net / path (1 = straight line; only for paths >= 1 bee length); speed per step between
consecutive points (bee lengths/s; median per stay); share of time moving (> 0.5 bee lengths/s); depth on the board
(0 = slit edge, 1 = front edge) at start and end. Hand clicks jitter by a few px, so short paths and speeds of sitting
bees are overestimated; the 0.5-bee/s threshold for "moving" absorbs that. Medians per class with a bootstrap 95 %
interval over stays (2,000, seed 0). The click lag (15 frames) shifts all points alike and does not change lengths.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tuersteher import style  # noqa: E402

FPS, TAU, T0, BEE = 59.94, 12.0, 0.25, 40.0
FILES = ["stays_V1_rec2123_seq063-065.csv", "stays_TR01_rec2123_seq016-016.csv", "stays_TR02_rec2123_seq038-038.csv",
         "stays_TR03_rec2123_seq056-056.csv"]
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", type=Path, default=ROOT / "reports/share/movement_paths")
ap.add_argument("--visuals", action="store_true", help="also reports/slides/movement_paths.png")
a = ap.parse_args()

poly = np.array(json.loads((ROOT / "config/roi.json").read_text())["recordings"]["2123"]["polygon"], float)
top = lambda x: np.interp(x, [poly[0, 0], poly[1, 0]], [poly[0, 1], poly[1, 1]])
bottom = lambda x: np.interp(x, [poly[3, 0], poly[2, 0]], [poly[3, 1], poly[2, 1]])
depth = lambda x, y: float(np.clip((y - top(x)) / (bottom(x) - top(x)), 0, 1))

stays = []
for fn in FILES:
    for r in csv.DictReader(open(ROOT / "data/ground_truth" / fn, newline="")):
        if r.get("status", "done") == "open" or "wasp" in r["flags"]:
            continue
        s, e = int(r["start_frame"]), int(r["end_frame"])
        t = (e - s + 1) / FPS
        if t <= T0:
            continue
        wps = sorted(tuple(int(v) for v in w.split(":")) for w in r["waypoints"].split(";") if w)
        pts = sorted({p[0]: p for p in [(s, float(r["start_x"]), float(r["start_y"]))] + [(f, float(x), float(y)) for f, x, y in wps
                                                                                            if s < f < e]
                      + [(e, float(r["end_x"]), float(r["end_y"]))]}.values())
        P = np.array(pts, float)
        if len(P) < 3:
            continue
        sc, ec = r["start_censored"] != "no", r["end_censored"] != "no"
        cls = "lingering" if t > TAU else ("passing" if not (sc or ec) else "unknown")
        seg = np.hypot(np.diff(P[:, 1]), np.diff(P[:, 2])) / BEE
        dt = np.diff(P[:, 0]) / FPS
        ok = dt > 0
        v = seg[ok] / dt[ok]
        path = float(seg.sum()); net = float(np.hypot(P[-1, 1] - P[0, 1], P[-1, 2] - P[0, 2]) / BEE)
        stays.append(dict(clip=fn.split("_")[1], cls=cls, t=t, path=path, net=net, straight=net / path if path >= 1 else np.nan,
                          speed=float(np.median(v)) if len(v) else np.nan,
                          moving=float(dt[ok][v > 0.5].sum() / dt[ok].sum()) if dt[ok].sum() else np.nan,
                          d0=depth(P[0, 1], P[0, 2]), d1=depth(P[-1, 1], P[-1, 2]), start=r["start_type"], end=r["end_type"],
                          xy=P[:, 1:].tolist()))

rng = np.random.default_rng(a.seed)
MEAS = [("t", "stay (s)"), ("path", "path length (bee lengths)"), ("net", "net displacement (bee lengths)"),
        ("straight", "straightness (net / path)"), ("speed", "median speed (bee lengths / s)"),
        ("moving", "share of time moving"), ("d0", "depth at start (0 slit, 1 front)"), ("d1", "depth at end")]


def med_ci(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if not len(v):
        return [np.nan, np.nan, np.nan, 0]
    b = [np.median(rng.choice(v, len(v))) for _ in range(a.boot)]
    return [float(np.median(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int(len(v))]


res = dict(n=len(stays), files=FILES, bee_px=BEE, tau=TAU, classes={})
for c in ("passing", "lingering", "unknown"):
    S = [x for x in stays if x["cls"] == c]
    res["classes"][c] = dict(n=len(S), **{k: med_ci([x[k] for x in S]) for k, _ in MEAS},
                             ends={e: sum(x["end"] == e for x in S) for e in sorted({x["end"] for x in S})},
                             starts={e: sum(x["start"] == e for x in S) for e in sorted({x["start"] for x in S})})
a.out.mkdir(parents=True, exist_ok=True)
(a.out / "movement_paths.json").write_text(json.dumps({k: v for k, v in res.items()}, indent=1))
fmt = lambda m: f"{m[0]:.2f} [{m[1]:.2f}, {m[2]:.2f}] (n {m[3]})" if m[3] else "-"
md = ["# How bees move during a stay (hand-clicked paths, 2123: V1 val + TR01-TR03 train)", "",
      f"`scripts/56_movement_paths.py`; {len(stays)} hand stays longer than {T0:g} s; 1 bee length = {BEE:g} px; tau {TAU:g} s "
      "(frozen). Medians with a bootstrap 95 % interval over stays. Descriptive only (how far, how fast), no movement types.",
      "", "| measure | passing | lingering | unknown (censored < tau) |", "|---|---|---|---|"]
for k, lab in MEAS:
    md.append(f"| {lab} | " + " | ".join(fmt(res["classes"][c][k]) for c in ("passing", "lingering", "unknown")) + " |")
md += ["", "Where stays start and end (counts):"]
for c in ("passing", "lingering"):
    R = res["classes"][c]
    md.append(f"- {c}: start " + ", ".join(f"{k} {v}" for k, v in sorted(R["starts"].items(), key=lambda z: -z[1]))
              + "; end " + ", ".join(f"{k} {v}" for k, v in sorted(R["ends"].items(), key=lambda z: -z[1])))
md += ["", "Caveats: hand clicks jitter by a few px (path length and speed of sitting bees slightly overestimated); "
       "TR windows end at 10 s, so their long stays are censored and counted as lingering only if seen > 12 s (V1 is "
       "followed to the end); one recording (2123), selected clips (V1 crowded, TR windows start with bees on the board)."]
(a.out / "movement_paths.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLS = {"passing": "pass", "lingering": "linger", "unknown": "muted"}
style.use("report")
keys = ["path", "straight", "speed", "moving", "d0", "d1"]
fig, axes = plt.subplots(1, len(keys), figsize=(14, 3.6))
for ax, k in zip(axes, keys):
    for j, c in enumerate(("passing", "lingering", "unknown")):
        v = np.array([x[k] for x in stays if x["cls"] == c], float); v = v[np.isfinite(v)]
        if len(v):
            q = np.percentile(v, [10, 25, 50, 75, 90])
            ax.plot([j, j], [q[0], q[4]], color=style.C[COLS[c]], lw=1.5)
            ax.plot([j, j], [q[1], q[3]], color=style.C[COLS[c]], lw=7, solid_capstyle="butt")
            ax.plot([j - 0.18, j + 0.18], [q[2], q[2]], color=style.C["ink"], lw=2)
    ax.set_xticks([0, 1, 2], ["pass", "linger", "unknown"]); ax.set_title(dict(MEAS)[k], fontsize=9)
    ax.grid(axis="x", visible=False)
fig.suptitle("Hand-clicked stays, 2123 (V1 + TR01-03): p10-p90 line, p25-p75 bar, median tick", fontsize=10)
fig.tight_layout(); fig.savefig(a.out / "movement_paths.png"); plt.close(fig)
print("wrote", (a.out / "movement_paths.md").relative_to(ROOT))

if a.visuals:   # slide: every hand path drawn on the board, passing above, lingering below (no dataset pixels)
    style.use("slide")
    fig, axs = plt.subplots(2, 1, figsize=style.cm(style.BODY_CM[0], 9.6), sharex=True)
    for ax, c, lab in ((axs[0], "passing", "passiert"), (axs[1], "lingering", "verweilt")):
        S = [x for x in stays if x["cls"] == c]
        ax.fill_between([0, 1080], [top(0), top(1080)], [bottom(0), bottom(1080)], color=style.C["paper-2"], lw=0)
        ax.plot([0, 1080], [top(0), top(1080)], color=style.C["ink"], lw=style.pt("stroke-tau"))
        for x in S:
            P = np.array(x["xy"])
            ax.plot(P[:, 0], P[:, 1], color=style.C[COLS[c]], lw=1.1, alpha=0.55, solid_capstyle="round")
            ax.plot([P[-1, 0]], [P[-1, 1]], "o", ms=3, color=style.C[COLS[c]])
        R = res["classes"][c]
        ax.text(1.0, 1.04, f"{lab}: n = {R['n']}, Weg {style.de(R['path'][0], 1)} Bienenlängen, "
                f"in Bewegung {R['moving'][0] * 100:.0f} % der Zeit", transform=ax.transAxes, ha="right", va="bottom",
                color=style.C["green"] if c == "passing" else style.C["violet"], fontweight=600)
        ax.set_ylim(bottom(1080) + 6, top(0) - 6); ax.set_xlim(0, 1080); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(-8, top(0), "Flugloch", ha="right", va="center", color=style.C["ink-2"])
        ax.text(-8, bottom(0), "Vorderkante", ha="right", va="center", color=style.C["ink-2"])
    fig.subplots_adjust(left=0.17, right=0.99, top=0.9, bottom=0.12, hspace=0.45)
    fig.text(0.01, 0.01, f"von Hand geklickt (2123, Val + Train); Punkt = Ende; τ = 12 s",
             color=style.C["ink-2"], ha="left", va="bottom")
    p_ = ROOT / "reports/slides/movement_paths.png"
    fig.savefig(p_, transparent=True); plt.close(fig)
    print("visual:", p_.relative_to(ROOT))
