"""Phase 4 side track: summary of the detector comparison (decision 64) on val - one table, one chart.

Run:  .venv/bin/python scripts/35_compare_detectors.py
Input:  reports/detector/<model>/eval/comparison|external/<run>_val.json  (scripts/22_eval_masks.py --compare <v1 of the same seed>)
        reports/detector/yolo26/eval/learning_curve/y26s_l12_n40_s<seed>_val.json  (detector v1, both seeds)
        data/archive/models/session3|session4/<run>/run_info.json  (training minutes, epochs; session 4 = external pretraining)
Output: reports/detector/comparison/comparison_val.md   table (numbers only, safe for Git)
        reports/detector/comparison/comparison_val.png  paired difference to v1 per variant and seed (git-ignored, rebuilt here)
        reports/detector/comparison/all_models_val.png        every model, AP50 / F1 / AP50:95 with intervals (dot chart)
        reports/detector/comparison/all_models_table_val.png  every model, every Level-1 metric + cost (shaded table)
        reports/detector/comparison/scoreboard_f1_val.png     easy read: F1 bars on a full 0-1 axis, colour = kind of model
        reports/detector/comparison/labels_vs_ap50_val.png    easy read: hand-labelled frames vs. AP50 (labels vs. zero-shot)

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
ap.add_argument("--out", type=Path, default=ROOT / "reports/detector/comparison", help="output folder")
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
    ("y26s_seg_ext", "YOLO26s + external pretrain", "3 epochs on Sledevič v6 (SAM 2.1-b masks) before the same n40 fine-tune"),
]
SUB = "2123 all"
J = lambda p: json.loads(p.read_text())
v1 = {s: J(ROOT / f"reports/detector/yolo26/eval/learning_curve/y26s_l12_n40_s{s}_val.json")["groups"][SUB] for s in (0, 1)}
v1_info = {s: J(ROOT / f"data/models/session2/y26s_l12_n40_s{s}/run_info.json") for s in (0, 1)}
found = {p.stem: p for sub in ("comparison", "external") for p in (ROOT / "reports/detector").glob(f"*/eval/{sub}/*_val.json")}
MODEL_ROOTS = (ROOT / "data/models", ROOT / "data/archive/models")   # detector v1 + the archived comparison sessions
RUNDIR = {p.parent.name: p.parent for r in MODEL_ROOTS for p in r.glob("**/run_info.json")}
PRE_MIN = {J(p / "run_info.json")["best_sha256"]: J(p / "run_info.json")["train_minutes"] for p in RUNDIR.values()
           if J(p / "run_info.json").get("stage", "").startswith("stage 1")}


def train_min(ri):
    """Training minutes of a run; a stage-2 run also pays for its stage-1 pretraining (the honest cost)."""
    return ri["train_minutes"] + PRE_MIN.get(ri.get("init_weights_sha256"), 0)

rows = []
for pre, label, why in VARIANTS:
    for s in (0, 1):
        n = f"{pre}_l12_n40_s{s}"
        ev = J(found[f"{n}_val"])
        if not ev["pred"].endswith(f"{n}_val.json"):
            raise SystemExit(f"{n}: unexpected prediction file {ev['pred']}")
        ri = J(RUNDIR[n] / "run_info.json")
        rows.append(dict(pre=pre, label=label, why=why, seed=s, g=ev["groups"][SUB], conf=ev["conf"], ri=ri))
spread = {k: abs(v1[0][k]["value"] - v1[1][k]["value"]) for k in ("AP50", "AP50:95", "F1", "R")}

a.out.mkdir(parents=True, exist_ok=True)
f = lambda g, k: f"{g[k]['value']:.3f} [{g[k]['ci_frames'][0]:.3f}, {g[k]['ci_frames'][1]:.3f}]"
d = lambda g, k: f"{g['delta'][k]['value']:+.3f} [{g['delta'][k]['ci_frames'][0]:+.3f}, {g['delta'][k]['ci_frames'][1]:+.3f}]"
L = ["# Detector comparison on val (decision 64)", "",
     "Written by `scripts/35_compare_detectors.py`. All runs: 40 train frames (n40), labels v1.2, split v1, 2 seeds, same recipe as "
     "detector v1 (decision 54) unless the variant changes it; trained on Kaggle (T4, session 3; external pretrain: session 4), scored on the Mac with "
     "`scripts/22_eval_masks.py` on the 12 val frames (740 bees, 2123). Positive class = bee. Values: score [95 % bootstrap interval over frames]; "
     "difference = variant minus detector v1 of the same seed, on the same resampled frames.", "",
     f"Seed spread of detector v1 (|seed 0 - seed 1|): AP50 {spread['AP50']:.3f}, AP50:95 {spread['AP50:95']:.3f}, F1 {spread['F1']:.3f}. "
     "A difference counts only if its interval excludes 0 in both seeds and it is larger than this spread (S.44).", "",
     "| variant | seed | AP50 | AP50 − v1 | AP50:95 | AP50:95 − v1 | F1 (best-F1 point) | P / R | train min (epochs) |",
     "|---|---|---|---|---|---|---|---|---|"]
for s in (0, 1):
    g, ri = v1[s], v1_info[s]
    L.append(f"| **YOLO26s grey = detector v1** | {s} | {f(g, 'AP50')} | – | {f(g, 'AP50:95')} | – | {f(g, 'F1')} | "
             f"{g['P']['value']:.3f} / {g['R']['value']:.3f} | {train_min(ri):g} ({ri['epochs_run']}) |")
for r in rows:  # external pretrain: minutes = stage 1 + stage 2
    g, ri = r["g"], r["ri"]
    L.append(f"| {r['label']} | {r['seed']} | {f(g, 'AP50')} | {d(g, 'AP50')} | {f(g, 'AP50:95')} | {d(g, 'AP50:95')} | {f(g, 'F1')} | "
             f"{g['P']['value']:.3f} / {g['R']['value']:.3f} | {train_min(ri):g} ({ri['epochs_run']}) |")


def verdict(pre, k):
    rs = [r for r in rows if r["pre"] == pre]
    lo = [r["g"]["delta"][k]["ci_frames"] for r in rs]
    vals = [r["g"]["delta"][k]["value"] for r in rs]
    if all(h < 0 for _, h in lo) and all(abs(v) > spread[k] for v in vals):
        return "worse"
    if all(l_ > 0 for l_, _ in lo) and all(abs(v) > spread[k] for v in vals):
        return "better"
    return "no claim"


L += ["", "## Verdict per variant (rule above)", "",
      f"F1 and recall: each model at its own best-F1 point; seed spread of v1: F1 {spread['F1']:.3f}, recall {spread['R']:.3f}. "
      "Paired differences (seed 0 / seed 1) in brackets.", "",
      "| variant | tests | AP50 | AP50:95 | F1 | recall |", "|---|---|---|---|---|---|"]
dv = lambda pre, k: " / ".join(f"{r['g']['delta'][k]['value']:+.3f}" for r in rows if r["pre"] == pre)
for pre, label, why in VARIANTS:
    L.append(f"| {label} | {why} | " + " | ".join(f"{verdict(pre, k)} ({dv(pre, k)})" for k in ("AP50", "AP50:95", "F1", "R")) + " |")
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

# ---- second chart: every model tried so far (labels v1.2), three metrics, both seeds
ALL = [  # (group, label, run prefix or file stem without seed, colour)
    ("no learning", "baseline (tuned, bg subtraction)", "baseline_l12", NEUTRAL := "#6f6e69"),
    ("learning curve (YOLO26s)", "YOLO26s, 10 frames", "y26s_l12_n10", "#86b6ef"),
    ("learning curve (YOLO26s)", "YOLO26s, 20 frames", "y26s_l12_n20", "#2a78d6"),
    ("learning curve (YOLO26s)", "YOLO26s, 40 frames = detector v1", "y26s_l12_n40", "#184f95"),
    ("architecture (40 frames)", "YOLOv8s-seg", "y8s_grey_l12_n40", "#eb6834"),
    ("architecture (40 frames)", "YOLO11s-seg", "y11s_grey_l12_n40", "#eb6834"),
    ("model size (40 frames)", "YOLO26n-seg (3 M params)", "y26n_grey_l12_n40", "#1baf7a"),
    ("model size (40 frames)", "YOLO26m-seg (27 M params)", "y26m_grey_l12_n40", "#1baf7a"),
    ("crowd handling (40 frames)", "crowd class", "y26s_crowdclass_l12_n40", "#9b59b6"),
    ("crowd handling (40 frames)", "crowds not marked", "y26s_nocrowd_l12_n40", "#9b59b6"),
    ("augmentation (40 frames)", "no augmentation", "y26s_noaug_l12_n40", "#d03b3b"),
    ("external data (Sledevič v6)", "v6 pretrain + 40 frames", "y26s_seg_ext_l12_n40", "#2e8b8b"),
    ("external data (Sledevič v6)", "v6 only, none of our frames", "y26s_seg_pre_ext_s0", "#2e8b8b"),
    ("zero-shot (text prompt 'bee')", "YOLOE-26s", "yoloe26s_text_bee", "#8a8984"),
    ("zero-shot (text prompt 'bee')", "SAM 3, 644 px", "sam3_text_bee", "#b8860b"),
    ("zero-shot (text prompt 'bee')", "SAM 3, 1008 px (native)", "sam3_text_bee_i1008", "#b8860b"),
]
SINGLE = {"baseline_l12", "yoloe26s_text_bee", "sam3_text_bee", "sam3_text_bee_i1008", "y26s_seg_pre_ext_s0"}   # no seeds
allfound = {p.stem: p for p in (ROOT / "reports/detector").glob("**/eval/**/*_val.json") if not any(x.startswith("archive") for x in p.parts)}
human = J(allfound["human_ceiling_selfcheck_l12_val"])["groups"][SUB]
series = []
for grp, label, pre, col in ALL:
    stems = [f"{pre}_val"] if pre in SINGLE else [f"{pre}_s{s}_val" for s in (0, 1)]
    series.append((grp, label, col, [J(allfound[s])["groups"][SUB] for s in stems]))
METR = [("AP50", "Mask AP50 (headline)", (0.95, 0.995)), ("F1", "F1 at the best-F1 point", (0.92, 0.975)),
        ("AP50:95", "Mask AP50:95 (outline sharpness)", (0.58, 0.70))]
fig, axes = plt.subplots(1, 3, figsize=(15, 7.6), sharey=True)
ys = []
y = 0
for grp, label, col, gs in series[::-1]:
    ys.append(y); y += 1
for ax, (k, title, (x0, x1)) in zip(axes, METR):
    for yy, (grp, label, col, gs) in zip(ys, series[::-1]):
        for s, g in enumerate(gs):
            dy = 0 if len(gs) == 1 else (0.17 if s == 0 else -0.17)
            v, (lo, hi) = g[k]["value"], g[k]["ci_frames"]
            if v < x0:                                      # baseline lies far below the zoomed axis
                ax.annotate(f"← {v:.3f}", (x0, yy), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=INK2)
                continue
            ax.plot([max(lo, x0), min(hi, x1)], [yy + dy] * 2, color=col, lw=2, solid_capstyle="round")
            ax.plot(v, yy + dy, "o", ms=7, color=col, mfc=col if s == 0 else SURF, mew=2)
    if k == "F1":
        ax.axvline(human["F1"]["value"], color="#0ca30c", lw=1.2, ls="-.")
        ax.text(human["F1"]["value"], len(series) - 0.4, f" human re-label {human['F1']['value']:.3f}", fontsize=8.5, color=INK2, va="bottom")
    v1v = v1[0][k]["value"]
    ax.axvline(v1v, color="#184f95", lw=0.8, ls=":")
    ax.set_xlim(x0, x1); ax.set_title(title, loc="left", fontsize=11); ax.grid(axis="y", visible=False)
axes[0].set_yticks(ys, [f"{lab}" for _, lab, _, _ in series[::-1]])
prev = None                                                 # group separators + group names
for yy, (grp, *_rest) in zip(ys[::-1], series):
    if grp != prev:
        axes[0].text(-0.62, yy + 0.42, grp, transform=axes[0].get_yaxis_transform(), fontsize=8.5, color=MUTED, ha="left", va="bottom", style="italic")
        if prev is not None:
            for ax in axes:
                ax.axhline(yy + 0.5, color=GRID, lw=1)
    prev = grp
fig.suptitle("Every detector tried so far on val (2123, 12 frames, 740 bees): all trained models sit within ~0.01 AP50; SAM 3 without training comes close",
             x=0.01, y=0.99, ha="left", fontsize=12)
fig.text(0.01, 0.01, "Dot = score, line = 95 % bootstrap interval over frames; filled = seed 0, hollow = seed 1 (baseline and zero-shot: no seed). "
         "Axes are zoomed and do not start at 0; the non-learning baseline lies left of them (value at the arrow).\n"
         "Dotted line = detector v1 (seed 0). Human re-label: 2 val frames labelled twice (F1 only). Labels v1.2. "
         "Differences smaller than the seed spread are not claims (S.44).", ha="left", va="bottom", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0.04, 0.07, 1, 0.95))
fig.savefig(a.out / "all_models_val.png", dpi=200)
print("wrote", (a.out / "all_models_val.png").relative_to(ROOT))

# ---- third output: one table with every model and every Level-1 metric (+ cost), PNG + Markdown
import numpy as _np
from matplotlib.colors import LinearSegmentedColormap


def params_m(weights):
    import torch
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    m = ck.get("ema") or ck["model"]
    return sum(p.numel() for p in m.parameters()) / 1e6


TAB = [  # label, stems (1 or 2 seeds), train frames, params (M) or weights path, per-frame seconds (measured) or None
    ("baseline (no learning)", ["baseline_l12_val"], 0, 0.0, None),
    ("YOLO26s, 10 frames", ["y26s_l12_n10_s0_val", "y26s_l12_n10_s1_val"], 10, "y26s_l12_n10_s0", None),
    ("YOLO26s, 20 frames", ["y26s_l12_n20_s0_val", "y26s_l12_n20_s1_val"], 20, "y26s_l12_n20_s0", None),
    ("YOLO26s, 40 = detector v1", ["y26s_l12_n40_s0_val", "y26s_l12_n40_s1_val"], 40, "y26s_l12_n40_s0", 0.076),
    ("YOLOv8s-seg", ["y8s_grey_l12_n40_s0_val", "y8s_grey_l12_n40_s1_val"], 40, "y8s_grey_l12_n40_s0", None),
    ("YOLO11s-seg", ["y11s_grey_l12_n40_s0_val", "y11s_grey_l12_n40_s1_val"], 40, "y11s_grey_l12_n40_s0", None),
    ("YOLO26n-seg", ["y26n_grey_l12_n40_s0_val", "y26n_grey_l12_n40_s1_val"], 40, "y26n_grey_l12_n40_s0", None),
    ("YOLO26m-seg", ["y26m_grey_l12_n40_s0_val", "y26m_grey_l12_n40_s1_val"], 40, "y26m_grey_l12_n40_s0", None),
    ("YOLO26s crowd class", ["y26s_crowdclass_l12_n40_s0_val", "y26s_crowdclass_l12_n40_s1_val"], 40, "y26s_crowdclass_l12_n40_s0", None),
    ("YOLO26s crowds not marked", ["y26s_nocrowd_l12_n40_s0_val", "y26s_nocrowd_l12_n40_s1_val"], 40, "y26s_nocrowd_l12_n40_s0", None),
    ("YOLO26s no augmentation", ["y26s_noaug_l12_n40_s0_val", "y26s_noaug_l12_n40_s1_val"], 40, "y26s_noaug_l12_n40_s0", None),
    ("YOLO26s + v6 pretrain", ["y26s_seg_ext_l12_n40_s0_val", "y26s_seg_ext_l12_n40_s1_val"], 40, "y26s_seg_ext_l12_n40_s0", None),
    ("YOLO26s v6 only (none of our labels)", ["y26s_seg_pre_ext_s0_val"], 0, "y26s_seg_pre_ext_s0", None),
    ("YOLOE-26s zero-shot", ["yoloe26s_text_bee_val"], 0, "yoloe26s_text_bee", None),
    ("SAM 3 zero-shot, 644 px", ["sam3_text_bee_val"], 0, 848.0, 0.7),
    ("SAM 3 zero-shot, 1008 px", ["sam3_text_bee_i1008_val"], 0, 848.0, 1.6),
    ("human re-label (2 val frames only)", ["human_ceiling_selfcheck_l12_val"], None, None, None),
]
COLS = [  # key, header, higher is better, format
    ("AP50", "AP50", True, "{:.3f}"), ("AP50:95", "AP50:95", True, "{:.3f}"), ("P", "precision", True, "{:.3f}"),
    ("R", "recall", True, "{:.3f}"), ("F1", "F1", True, "{:.3f}"), ("iou_median", "mask IoU\nmedian", True, "{:.2f}"),
    ("count_abs_err", "board count\n|err| median", False, "{:.1f}"),
]
rows = []
for label, stems, nf, par, spf in TAB:
    gs = [J(allfound[s])["groups"][SUB] for s in stems]
    val = lambda k: [g[k]["value"] if isinstance(g[k], dict) else g[k] for g in gs]
    r = {"label": label, "frames": nf, "seeds": len(gs), "spf": spf}
    for k, *_ in COLS:
        v = val(k)
        r[k] = (float(_np.mean(v)), min(v), max(v))
    if label.startswith("human"):
        for k in ("AP50", "AP50:95", "iou_median"):
            r[k] = None if k != "iou_median" else r[k]       # hand labels have no scores -> no AP
    if isinstance(par, str):
        d = RUNDIR.get(par) or next((q for r in MODEL_ROOTS for q in r.glob(f"**/{par}") if (q / "weights/best.pt").exists()), None)
        r["params"] = params_m(d / "weights/best.pt") if d else None
        infos = [json.loads((RUNDIR[s.replace("_val", "")] / "run_info.json").read_text()) for s in stems if s.replace("_val", "") in RUNDIR]
        r["train_min"] = float(_np.mean([train_min(i) for i in infos])) if infos else None
    else:
        r["params"], r["train_min"] = par, None
    rows.append(r)

# markdown
H = ["model", "train frames", "params (M)"] + [c[1].replace("\n", " ") for c in COLS] + ["train min (T4)", "s / frame"]
L2 = ["", "## All models, all Level-1 metrics (val 2123, 12 frames, 740 bees)", "",
      "Mean of the 2 seeds, (min–max of the seeds) where trained twice; 95 % intervals per run are in the per-run reports and in "
      "`all_models_val.png`. Board count error: bees on the board per frame, predicted vs. labelled. s / frame: measured on the Mac "
      "(v1: CPU, batch 1; SAM 3: MPS); the other YOLO models are within ~×1–3 of v1 by size. Human re-label: 2 frames, no AP (no scores).", "",
      "| " + " | ".join(H) + " |", "|" + "---|" * len(H)]
fmt = lambda c, x: "–" if x is None else (c[3].format(x[0]) + (f" ({c[3].format(x[1])}–{c[3].format(x[2])})" if x[1] != x[2] else ""))
for r in rows:
    L2.append("| " + " | ".join([r["label"], "–" if r["frames"] is None else str(r["frames"]),
                                 "–" if r["params"] is None else f"{r['params']:.1f}"] + [fmt(c, r[c[0]]) for c in COLS] +
                                ["–" if r["train_min"] is None else f"{r['train_min']:.0f}", "–" if r["spf"] is None else f"{r['spf']:g}"]) + " |")
with open(a.out / "comparison_val.md", "a") as fh:
    fh.write("\n".join(L2) + "\n")

# PNG: a shaded table, per column darker = better (blue sequential ramp)
cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cfe0f6", "#86b6ef", "#2a78d6"])
fig, ax = plt.subplots(figsize=(15, 0.42 * len(rows) + 1.9))
ax.axis("off")
ncol = len(H)
xs = _np.cumsum([0, 2.5, 0.8, 0.9] + [1.05] * len(COLS) + [0.9])
HP = ["model", "train\nframes", "params\n(M)"] + [c[1] for c in COLS]
for j, h in enumerate(HP):
    ax.text(xs[j] + 0.05, len(rows) + 0.15, h, fontsize=9, color=INK2, ha="left", va="bottom", weight="bold", linespacing=1.1)
for i, r in enumerate(rows):
    y = len(rows) - 1 - i
    cells = [r["label"], "–" if r["frames"] is None else str(r["frames"]), "–" if r["params"] is None else f"{r['params']:.1f}"]
    for j, t in enumerate(cells):
        ax.text(xs[j] + 0.05, y + 0.5, t, fontsize=9, va="center", color=INK, weight="bold" if "v1" in r["label"] else "normal")
    for c_i, c in enumerate(COLS):
        x = r[c[0]]
        j = 3 + c_i
        vals = [rr[c[0]][0] for rr in rows if rr[c[0]] is not None]
        if x is not None:
            lo_, hi_ = min(vals), max(vals)
            s = (x[0] - lo_) / (hi_ - lo_ or 1)
            s = s if c[2] else 1 - s
            ax.add_patch(plt.Rectangle((xs[j], y + 0.06), xs[j + 1] - xs[j] - 0.04, 0.88, color=cmap(s), lw=0))
            txt = c[3].format(x[0]) + ("\n" + f"{c[3].format(x[1])}–{c[3].format(x[2])}" if x[1] != x[2] else "")
            ax.text(xs[j] + 0.06, y + 0.5, txt, fontsize=8.2 if "\n" in txt else 9, va="center", color="#ffffff" if s > 0.75 else INK, linespacing=1.0)
        else:
            ax.text(xs[j] + 0.06, y + 0.5, "–", fontsize=9, va="center", color=MUTED)
    j = 3 + len(COLS)
    ax.text(xs[j] + 0.05, y + 0.5, ("–" if r["train_min"] is None else f"{r['train_min']:.0f}") + " / " +
            ("–" if r["spf"] is None else f"{r['spf']:g}"), fontsize=9, va="center", color=INK2)
H_last = "train min (T4) / s per frame (Mac)"
ax.text(xs[3 + len(COLS)] + 0.05, len(rows) + 0.15, "train min (T4) /\ns per frame (Mac)", fontsize=9, color=INK2, va="bottom", weight="bold", linespacing=1.1)
for i in range(len(rows) + 1):
    ax.plot([0, xs[-1] + 1.6], [i, i], color=GRID, lw=0.6)
ax.set_xlim(0, xs[-1] + 1.7); ax.set_ylim(-0.2, len(rows) + 1.1)
fig.suptitle("All detectors on val (2123, 12 frames, 740 bees): every Level-1 metric", x=0.01, y=0.995, ha="left", fontsize=12)
fig.text(0.01, 0.005, "Per column, darker = better (for the count error: lower = darker). Two lines in a cell = mean of 2 seeds over the seed range. "
         "95 % intervals: all_models_val.png and the per-run reports. Labels v1.2; operating point = best F1 per model.",
         fontsize=8, color=MUTED, ha="left", va="bottom")
fig.tight_layout(rect=(0, 0.03, 1, 0.97))
fig.savefig(a.out / "all_models_table_val.png", dpi=200)
print("wrote", (a.out / "all_models_table_val.png").relative_to(ROOT))

# ---- easy-read charts from the same rows: (4) scoreboard bars, (5) labelled frames vs. AP50
KIND_COL = {"no learning": "#6f6e69", "fine-tuned": "#2a78d6", "other data only": "#2e8b8b", "zero-shot": "#eb6834", "human": "#0ca30c"}
def kind(lbl):
    return ("no learning" if lbl.startswith("baseline") else "zero-shot" if "zero-shot" in lbl
            else "other data only" if "v6 only" in lbl
            else "human" if lbl.startswith("human") else "fine-tuned")

# (4) scoreboard: F1 per model, full 0-1 axis, sorted, colour = kind
srt = sorted(rows, key=lambda r: r["F1"][0])
fig, ax = plt.subplots(figsize=(9.5, 0.36 * len(srt) + 1.6))
for y, r in enumerate(srt):
    k = kind(r["label"]); v = r["F1"][0]
    ax.barh(y, v, color=KIND_COL[k], height=0.62, edgecolor=SURF)
    ax.text(v + 0.008, y, f"{v:.3f}", va="center", fontsize=9, color=INK2)
ax.set_yticks(range(len(srt)), [r["label"] for r in srt], fontsize=9)
for t_, r in zip(ax.get_yticklabels(), srt):
    if "v1" in r["label"]:
        t_.set_fontweight("bold")
ax.set_xlim(0, 1.06); ax.set_xlabel("F1 (share of bees found and right, at each model's best threshold)")
ax.grid(axis="y", visible=False)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=c_, label=k_) for k_, c_ in KIND_COL.items()], loc="upper left", bbox_to_anchor=(0.01, 0.955),
           ncol=5, fontsize=9, frameon=False)
fig.suptitle("Scoreboard: every trained model is close to the human re-label; only the baseline and YOLOE fall behind",
             x=0.01, y=0.99, ha="left", fontsize=11.5)
fig.text(0.01, 0.01, "Val 2123, 12 frames, 740 bees, labels v1.2. Fine-tuned = mean of 2 seeds. Other data only = trained on Sledevič v6, none of our labels. Human re-label: 2 val frames only. "
         "Intervals: all_models_val.png.", fontsize=8, color=MUTED, ha="left", va="bottom")
fig.tight_layout(rect=(0, 0.03, 1, 0.92))
fig.savefig(a.out / "scoreboard_f1_val.png", dpi=200)
print("wrote", (a.out / "scoreboard_f1_val.png").relative_to(ROOT))

# (5) labelled frames vs. AP50: the data-centric story (S.83-84)
fig, ax = plt.subplots(figsize=(8.5, 5.2))
lc = [r for r in rows if r["label"].startswith("YOLO26s, ")]                       # learning curve 10 / 20 / 40
ax.plot([r["frames"] for r in lc], [r["AP50"][0] for r in lc], "-", color=KIND_COL["fine-tuned"], lw=2, zorder=2)
for r in rows:
    if r["AP50"] is None or r["frames"] is None:
        continue
    k = kind(r["label"]); x = r["frames"]
    jitter = {"YOLOv8s-seg": -1.2, "YOLO11s-seg": -0.6, "YOLO26n-seg": 0.6, "YOLO26m-seg": 1.2}.get(r["label"], 0)
    big = r in lc or k != "fine-tuned"
    ax.plot(x + jitter, r["AP50"][0], "o", ms=9 if big else 6, color=KIND_COL[k], mec=SURF, mew=1, zorder=3, alpha=1 if big else 0.55)
lab = {"baseline (no learning)": (1.5, 0, "left", None), "YOLOE-26s zero-shot": (1.5, 0, "left", None),
       "SAM 3 zero-shot, 644 px": (1.5, -0.004, "left", None), "SAM 3 zero-shot, 1008 px": (1.5, 0.03, "left", None),
       "YOLO26s v6 only (none of our labels)": (1.5, -0.035, "left", "trained on 6,644 other-hive frames, none of ours"),
       "YOLO26s, 10 frames": (0, 0.045, "center", "10 frames"), "YOLO26s, 20 frames": (0, 0.045, "center", "20 frames"),
       "YOLO26s, 40 = detector v1": (0, 0.045, "center", "40 = detector v1")}
for r in rows:
    if r["label"] in lab:
        dx, dy, ha, short = lab[r["label"]]
        ax.text(r["frames"] + dx, r["AP50"][0] + dy, short or r["label"].replace(" zero-shot", ""),
                fontsize=9, color=INK2, ha=ha, va="center")
ax.text(41.5, 0.90, "other architectures,\nsizes, crowd,\naugmentation and\nexternal-pretrain\nvariants (faint dots,\nall ~0.98)", fontsize=8.5, color=MUTED, va="top")
ax.set_xlim(-2, 52); ax.set_ylim(0, 1.08)
ax.text(20, 1.065, "YOLO26s learning curve", fontsize=8.5, color=KIND_COL["fine-tuned"], ha="center"); ax.set_xticks([0, 10, 20, 40])
ax.set_xlabel("hand-labelled training frames (0 = no training on our data)"); ax.set_ylabel("mask AP50 on val")
for k_ in ("no learning", "zero-shot", "other data only", "fine-tuned"):
    ax.plot([], [], "o", color=KIND_COL[k_], ms=8, label=k_)
ax.legend(loc="lower right", fontsize=9)
fig.suptitle("10 labelled frames beat every model that saw none of our labels; more frames add little",
             x=0.01, y=0.99, ha="left", fontsize=11.5)
fig.text(0.01, 0.01, "Val 2123, 12 frames, 740 bees. Fine-tuned points = mean of 2 seeds. SAM 3 comes close without labels but is 20× slower "
         "(1.6 vs 0.08 s/frame).", fontsize=8, color=MUTED, ha="left", va="bottom")
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.savefig(a.out / "labels_vs_ap50_val.png", dpi=200)
print("wrote", (a.out / "labels_vs_ap50_val.png").relative_to(ROOT))
