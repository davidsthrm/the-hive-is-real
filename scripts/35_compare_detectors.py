"""Phase 4 side track: summary of the detector comparison (decision 64) on val - one table, one chart.

Run:  .venv/bin/python scripts/35_compare_detectors.py
Input:  reports/models/<model>/eval/comparison/<run>_val.json  (scripts/22_eval_masks.py --compare <v1 of the same seed>)
        reports/models/yolo26/eval/learning_curve/y26s_l12_n40_s<seed>_val.json  (detector v1, both seeds)
        data/models/session3/<run>/run_info.json  (training minutes, epochs)
Output: reports/phase4/comparison/comparison_val.md   table (numbers only, safe for Git)
        reports/phase4/comparison/comparison_val.png  paired difference to v1 per variant and seed (git-ignored, rebuilt here)

Why this way:
- Paired differences (same resampled frames for both models) are much tighter than comparing two separate intervals.
- Each variant is compared with v1 of the SAME seed, and v1's own seed spread is drawn as a band: a difference counts
  only if its interval excludes 0 in both seeds and it is larger than the seed spread (lecture S.44).
- Reads saved score files only, never a model: re-drawing never changes a number.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", type=Path, default=ROOT / "reports/phase4/comparison", help="output folder")
a = ap.parse_args()

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VARIANTS = [  # run prefix, label, what it tests
    ("y8s_grey", "YOLOv8s-seg", "older architecture, same recipe"),
    ("y11s_grey", "YOLO11s-seg", "previous architecture, same recipe"),
    ("y26n_grey", "YOLO26n-seg", "smaller model"),
    ("y26m_grey", "YOLO26m-seg", "larger model"),
    ("y26s_crowdclass", "YOLO26s crowd class", "crowds as a 2nd class instead of greyed out"),
    ("y26s_nocrowd", "YOLO26s crowds not marked", "no greying, no class: crowd pixels are background"),
    ("y26s_noaug", "YOLO26s no augmentation", "mosaic, flips, HSV, scale, translate off"),
]
SUB = "2123 all"
J = lambda p: json.loads(p.read_text())
v1 = {s: J(ROOT / f"reports/models/yolo26/eval/learning_curve/y26s_l12_n40_s{s}_val.json")["groups"][SUB] for s in (0, 1)}
v1_info = {s: J(ROOT / f"data/models/session2/y26s_l12_n40_s{s}/run_info.json") for s in (0, 1)}
found = {p.stem: p for p in (ROOT / "reports/models").glob("*/eval/comparison/*_val.json")}
rows = []
for pre, label, why in VARIANTS:
    for s in (0, 1):
        n = f"{pre}_l12_n40_s{s}"
        ev = J(found[f"{n}_val"])
        if not ev["pred"].endswith(f"{n}_val.json"):
            raise SystemExit(f"{n}: unexpected prediction file {ev['pred']}")
        ri = J(ROOT / f"data/models/session3/{n}/run_info.json")
        rows.append(dict(pre=pre, label=label, why=why, seed=s, g=ev["groups"][SUB], conf=ev["conf"], ri=ri))
spread = {k: abs(v1[0][k]["value"] - v1[1][k]["value"]) for k in ("AP50", "AP50:95", "F1")}

a.out.mkdir(parents=True, exist_ok=True)
f = lambda g, k: f"{g[k]['value']:.3f} [{g[k]['ci_frames'][0]:.3f}, {g[k]['ci_frames'][1]:.3f}]"
d = lambda g, k: f"{g['delta'][k]['value']:+.3f} [{g['delta'][k]['ci_frames'][0]:+.3f}, {g['delta'][k]['ci_frames'][1]:+.3f}]"
L = ["# Detector comparison on val (decision 64)", "",
     "Written by `scripts/35_compare_detectors.py`. All runs: 40 train frames (n40), labels v1.2, split v1, 2 seeds, same recipe as "
     "detector v1 (decision 54) unless the variant changes it; trained on Kaggle (T4, session 3), scored on the Mac with "
     "`scripts/22_eval_masks.py` on the 12 val frames (740 bees, 2123). Positive class = bee. Values: score [95 % bootstrap interval over frames]; "
     "difference = variant minus detector v1 of the same seed, on the same resampled frames.", "",
     f"Seed spread of detector v1 (|seed 0 - seed 1|): AP50 {spread['AP50']:.3f}, AP50:95 {spread['AP50:95']:.3f}, F1 {spread['F1']:.3f}. "
     "A difference counts only if its interval excludes 0 in both seeds and it is larger than this spread (S.44).", "",
     "| variant | seed | AP50 | AP50 − v1 | AP50:95 | AP50:95 − v1 | F1 (best-F1 point) | P / R | train min (epochs) |",
     "|---|---|---|---|---|---|---|---|---|"]
for s in (0, 1):
    g, ri = v1[s], v1_info[s]
    L.append(f"| **YOLO26s grey = detector v1** | {s} | {f(g, 'AP50')} | – | {f(g, 'AP50:95')} | – | {f(g, 'F1')} | "
             f"{g['P']['value']:.3f} / {g['R']['value']:.3f} | {ri['train_minutes']} ({ri['epochs_run']}) |")
for r in rows:
    g, ri = r["g"], r["ri"]
    L.append(f"| {r['label']} | {r['seed']} | {f(g, 'AP50')} | {d(g, 'AP50')} | {f(g, 'AP50:95')} | {d(g, 'AP50:95')} | {f(g, 'F1')} | "
             f"{g['P']['value']:.3f} / {g['R']['value']:.3f} | {ri['train_minutes']} ({ri['epochs_run']}) |")


def verdict(pre, k):
    rs = [r for r in rows if r["pre"] == pre]
    lo = [r["g"]["delta"][k]["ci_frames"] for r in rs]
    vals = [r["g"]["delta"][k]["value"] for r in rs]
    if all(h < 0 for _, h in lo) and all(abs(v) > spread[k] for v in vals):
        return "worse"
    if all(l_ > 0 for l_, _ in lo) and all(abs(v) > spread[k] for v in vals):
        return "better"
    return "no claim"


L += ["", "## Verdict per variant (rule above)", "", "| variant | tests | AP50 | AP50:95 |", "|---|---|---|---|"]
for pre, label, why in VARIANTS:
    L.append(f"| {label} | {why} | {verdict(pre, 'AP50')} | {verdict(pre, 'AP50:95')} |")
L += ["", "Level 1 leaves crowd regions out of the score (ignore regions), so the crowd variants can only show their effect "
      "outside crowds here; their effect on tracks next to crowds is a Level-3 question (tracker x detector grid)."]
(a.out / "comparison_val.md").write_text("\n".join(L) + "\n")
print("wrote", (a.out / "comparison_val.md").relative_to(ROOT))

# chart: paired difference, two panels, one row per variant, seed 0 filled / seed 1 hollow, seed-spread band
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
BLUE = "#2a78d6"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
labels = [v[1] for v in VARIANTS]
for ax, k, title in zip(axes, ["AP50", "AP50:95"], ["Mask AP50 (headline): variant − v1", "Mask AP50:95 (outline sharpness): variant − v1"]):
    ax.axvspan(-spread[k], spread[k], color=GRID, alpha=0.7, lw=0)
    ax.axvline(0, color=MUTED, lw=1)
    for y, (pre, label, _) in enumerate(VARIANTS[::-1]):
        for r in [r for r in rows if r["pre"] == pre]:
            dy = 0.15 if r["seed"] == 0 else -0.15
            dv = r["g"]["delta"][k]
            ax.plot(dv["ci_frames"], [y + dy] * 2, color=BLUE, lw=2, solid_capstyle="round")
            ax.plot(dv["value"], y + dy, "o", ms=7, color=BLUE, mfc=BLUE if r["seed"] == 0 else SURF, mew=2)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("difference (positive = better than detector v1)")
axes[0].set_yticks(range(len(labels)), labels[::-1])
lim = max(abs(v) for r in rows for k in ("AP50", "AP50:95") for v in r["g"]["delta"][k]["ci_frames"]) + 0.005
for ax in axes:
    ax.set_xlim(-lim, lim)
fig.suptitle("No variant beats detector v1 (YOLO26s, crowds greyed out) on val; only switching augmentation off costs outline quality",
             x=0.01, y=0.99, ha="left", fontsize=12)
fig.text(0.01, 0.01, "Dot = paired difference to v1 of the same seed, line = 95 % bootstrap interval over the 12 val frames (740 bees). "
         "Filled = seed 0, hollow = seed 1.\nGrey band = seed spread of v1 itself: differences inside it are not claims (S.44). "
         "Crowd regions are ignore regions at this level.", ha="left", va="bottom", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.08, 1, 0.95))
fig.savefig(a.out / "comparison_val.png", dpi=200)
print("wrote", (a.out / "comparison_val.png").relative_to(ROOT))
