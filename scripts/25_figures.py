"""Phase 3: figures of the detector results on val (charts for the slides + local error overlays).

Run:  python scripts/25_figures.py                       learning curve (session 2) + overlays of detector v1 (y26s_l12_n40_s0)
      python scripts/25_figures.py --set m1_prelabel       the M1 charts of session 1 (incl. the pre-label confidence bins)
Input:  reports/models/**/eval/<name>.json and _pr.csv (from 22_eval_masks.py; found by file name, archive_* folders skipped),
        data/models/**/<run>/results.csv + run_info.json,
        data/predictions/<run>_val.json, data/converted/<gt>/coco/val.json, data/images_v2/round<N>/ (overlays only)
Output: reports/models/yolo26/figures/<set>/
          learning_curve_val.png  (set learning_curve) AP50, F1, AP50:95 with intervals vs. train frames, both seeds,
                                baseline and human ceiling as reference lines
          scores_val.png        AP50 and F1 with 95 % bootstrap intervals, baselines vs. the four M1 runs
          pr_val.png            precision-recall curves, operating points marked
          training_curves.png   Ultralytics' own val mask mAP50:95 per epoch, epoch of best.pt marked
          confidence_val.png    (set m1_prelabel) detections per confidence bin: right / false alarm / in ignore region (pre-label thresholds)
          overlays_<run>/       every val frame with right / false alarm / missed bee / ignore region drawn in,
                                plus contact_sheet.png. Dataset pixels: local only (reports/**/*.png is git-ignored).
        The charts hold numbers only (no dataset pixels); as PNGs they are git-ignored too and rebuilt by this script.

Why this way:
- Charts read the saved score files, never the model: re-drawing never changes a number (same idea as the renderer).
- Overlays use the scorer's own matching (scoring.match), so a green outline is exactly a "right" in the report.
- Only the val split: test stays locked until the end of Phase 4.
- Colours: categorical blue = grey variant, orange = crowd-class variant, neutral grey = baselines; seed 1 is dashed /
  hollow, so colour never carries identity alone. Right / false / missed use the fixed status colours plus a legend.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOUND = {p.stem: p for p in sorted((ROOT / "reports/models").glob("**/eval/**/*.json")) if not any(x.startswith("archive") for x in p.parts)}

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--set", choices=["learning_curve", "m1_prelabel"], default="learning_curve", help="which runs (default learning_curve)")
ap.add_argument("--overlay-run", help="run drawn on the frames (default: y26s_l12_n40_s0 = detector v1, or y26s_grey_n10_s0 for m1_prelabel)")
ap.add_argument("--gt", default="v1.2_round12_img2", help="folder under data/converted/ with the labels")
ap.add_argument("--out", type=Path, help="output folder (default reports/models/yolo26/figures/<set>)")
ap.add_argument("--no-overlays", action="store_true", help="charts only")
a = ap.parse_args()
LC = a.set == "learning_curve"
a.overlay_run = a.overlay_run or ("y26s_l12_n40_s0" if LC else "y26s_grey_n10_s0")
a.out = a.out or ROOT / "reports/models/yolo26/figures" / a.set
RUNS = [f"y26s_l12_n{n}_s{s}" for n in (10, 20, 40) for s in (0, 1)] if LC else \
       ["y26s_grey_n10_s0", "y26s_grey_n10_s1", "y26s_crowdclass_n10_s0", "y26s_crowdclass_n10_s1"]

import cv2  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from pycocotools import mask as M  # noqa: E402
from tuersteher.scoring import BEE, load_predictions, match, roi_in_strip  # noqa: E402

# reference palette (dataviz skill, light mode); validated: blue/orange pass all six checks
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
BLUE, ORANGE, NEUTRAL = "#2a78d6", "#eb6834", "#6f6e69"
GOOD, CRIT, WARN = "#0ca30c", "#d03b3b", "#fab219"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False})

SIZE = {10: "#86b6ef", 20: "#2a78d6", 40: "#184f95"}     # one hue, light -> dark = more train frames (sequential ramp)
STYLE = {  # name -> label, colour, line style, filled marker
    "baseline_naive_l12_val": ("baseline naive", NEUTRAL, ":", False),
    "baseline_l12_val": ("baseline tuned", NEUTRAL, "-", True),
    "y26s_grey_n10_s0_l12_val": ("YOLO26s grey, seed 0", BLUE, "-", True),
    "y26s_grey_n10_s1_l12_val": ("YOLO26s grey, seed 1", BLUE, "--", False),
    "y26s_crowdclass_n10_s0_val": ("YOLO26s crowd class, seed 0 (v1.1)", ORANGE, "-", True),   # only scored on the v1.1 labels
    "y26s_crowdclass_n10_s1_val": ("YOLO26s crowd class, seed 1 (v1.1)", ORANGE, "--", False),
}
if LC:
    STYLE = {k: v for k, v in STYLE.items() if k.startswith("baseline")}
    STYLE.update({f"y26s_l12_n{n}_s{s}_val": (f"YOLO26s, {n} frames, seed {s}", SIZE[n], "-" if s == 0 else "--", s == 0)
                  for n in (10, 20, 40) for s in (0, 1)})
a.out.mkdir(parents=True, exist_ok=True)
ev = {n: json.loads(FOUND[n].read_text()) for n in STYLE if n in FOUND}
missing = sorted(set(STYLE) - set(ev))
if missing:
    sys.exit(f"Stopped: score files missing under reports/models/: {missing} (run 22_eval_masks.py first)")
SUB = "2123 all"
foot = lambda fig, txt: fig.text(0.01, 0.01, txt, ha="left", va="bottom", fontsize=8, color=MUTED)


def save(fig, name):
    fig.savefig(a.out / name, dpi=200)
    plt.close(fig)
    print("wrote", (a.out / name).relative_to(ROOT))


# 1. scores with intervals: two panels (AP50 | F1), one row per model, dot + 95 % interval
names = list(STYLE)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, key, title in zip(axes, ["AP50", "F1"], ["Mask AP50", "F1 at the operating point"]):
    for y, n in enumerate(names[::-1]):
        lab, col, ls, filled = STYLE[n]
        g = ev[n]["groups"][SUB][key]
        lo, hi = g["ci_frames"]
        ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round")
        ax.plot(g["value"], y, "o", ms=8, color=col, mfc=col if filled else SURF, mew=2)
        right = hi < 0.85                                     # label beside the interval, on the side with room
        ax.text(hi + 0.02 if right else lo - 0.02, y, f"{g['value']:.3f}", va="center",
                ha="left" if right else "right", fontsize=9, color=INK2)
    ax.set_xlim(0, 1.0); ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(names)), [STYLE[n][0] for n in names[::-1]])
fig.suptitle(("YOLO26s by number of train frames" if LC else "Detector M1") + " vs. non-learning baseline on val (2123, 12 frames, 740 bees)",
             x=0.01, y=0.99, ha="left", fontsize=12)
foot(fig, "Dot = score, line = 95 % bootstrap interval over frames. Hollow = seed 1. Operating point = best F1 on val. "
          + ("Labels v1.2." if LC else "Labels v1.2 (crowd class: v1.1)."))
fig.tight_layout(rect=(0, 0.05, 1, 0.97)); save(fig, "scores_val.png")

# 2. precision-recall curves (naive baseline left out: AP50 0.01 lies on the axis)
fig, ax = plt.subplots(figsize=(6.4, 5))
for n in names[1:]:
    if LC and n.endswith("_s1_val"):
        continue                                              # seed 1 lies on top of seed 0; it is in scores_val.png
    lab, col, ls, filled = STYLE[n]
    rows = [r for r in csv.DictReader(open(FOUND[n].with_name(f"{n}_pr.csv"))) if r["subgroup"] == SUB]
    R = np.array([float(r["recall"]) for r in rows]); P = np.array([float(r["precision"]) for r in rows])
    ax.plot(R, P, ls, color=col, lw=2, label=lab)
    g = ev[n]["groups"][SUB]
    ax.plot(g["R"]["value"], g["P"]["value"], "o", ms=8, color=col, mfc=col if filled else SURF, mew=2, zorder=5,
            markeredgecolor=col)
ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.01); ax.set_xlabel("recall (share of labelled bees found)")
ax.set_ylabel("precision (share of detections that are bees)")
ax.set_title("Precision-recall on val, mask IoU >= 0.5", loc="left", fontsize=11)
ax.legend(loc="lower left", fontsize=9)
foot(fig, "Dots = operating points (best F1). Naive baseline (AP50 0.01) not shown.")
fig.tight_layout(rect=(0, 0.04, 1, 1)); save(fig, "pr_val.png")

# 3. training curves: Ultralytics' own val metric (no ignore regions), epoch of best.pt = max box+mask mAP50:95
run_dirs = {p.parent.name: p.parent for p in (ROOT / "data/models").glob("**/run_info.json") if p.parent.name in RUNS}
panels = [(f"l12_n{n}", SIZE[n], f"{n} train frames") for n in (10, 20, 40)] if LC else \
         [("grey_n10", BLUE, "grey variant (crowds greyed out)"), ("crowdclass_n10", ORANGE, "crowd-class variant (mean of bee + crowd class)")]
fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.6), sharey=True)
for ax, (variant, col, title) in zip(axes, panels):
    for seed, ls in [(0, "-"), (1, "--")]:
        name = f"y26s_{variant}_s{seed}"
        if name not in run_dirs:
            continue
        rows = list(csv.DictReader(open(run_dirs[name] / "results.csv")))
        rows = [{k.strip(): v for k, v in r.items()} for r in rows]
        ep = np.array([int(r["epoch"]) for r in rows])
        m = np.array([float(r["metrics/mAP50-95(M)"]) for r in rows])
        fit = m + np.array([float(r["metrics/mAP50-95(B)"]) for r in rows])
        b = int(np.argmax(fit))
        ax.plot(ep, m, ls, color=col, lw=1.6, label=f"seed {seed}: best.pt = epoch {ep[b]}, stopped at {ep[-1]}")
        ax.plot(ep[b], m[b], "o", ms=8, color=col, mfc=col if seed == 0 else SURF, mew=2, zorder=5)
    ax.set_title(title, loc="left", fontsize=11); ax.set_xlabel("epoch"); ax.legend(loc="lower right", fontsize=8.5)
axes[0].set_ylabel("Ultralytics val mask mAP50:95"); axes[0].set_ylim(0, 1)
fig.suptitle(("Learning curve runs" if LC else "Training on 10 frames") + ": Ultralytics' validation metric per epoch", x=0.01, y=0.99, ha="left", fontsize=12)
foot(fig, "Ultralytics' metric knows no ignore regions and only picks best.pt; reported scores come from 22_eval_masks.py. "
          "Early stop after 100 epochs without gain.")
fig.tight_layout(rect=(0, 0.05, 1, 0.97)); save(fig, "training_curves.png")

# matching of the overlay run (the scorer's own rules)
coco = json.loads((ROOT / "data/converted" / a.gt / "coco/val.json").read_text())
images, anns = coco["images"], coco["annotations"]
preds, _, _ = load_predictions(ROOT / "data/predictions" / f"{a.overlay_run}_val.json", images)
frames = match(images, anns, preds)
conf = ev[f"{a.overlay_run}_val" if LC else f"{a.overlay_run}_l12_val"]["conf"]

# 4a. learning curve (set learning_curve): three small multiples, one axis each, seeds side by side
if LC:
    hc = json.loads(FOUND["human_ceiling_selfcheck_l12_val"].read_text())["groups"][SUB]
    base = ev["baseline_l12_val"]["groups"][SUB]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for ax, key, title, lo_y in zip(axes, ["AP50", "F1", "AP50:95"], ["Mask AP50 (headline)", "F1 at the operating point", "Mask AP50:95 (outline sharpness)"],
                                    [0.90, 0.90, 0.55]):
        for s, dx in [(0, -0.6), (1, 0.6)]:
            xs, ys = [], []
            for n in (10, 20, 40):
                g = ev[f"y26s_l12_n{n}_s{s}_val"]["groups"][SUB][key]
                lo, hi = g["ci_frames"]
                ax.plot([n + dx, n + dx], [lo, hi], color=SIZE[n], lw=2, solid_capstyle="round")
                ax.plot(n + dx, g["value"], "o", ms=8, color=SIZE[n], mfc=SIZE[n] if s == 0 else SURF, mew=2, zorder=5)
                xs.append(n + dx); ys.append(g["value"])
            ax.plot(xs, ys, "-" if s == 0 else "--", color=INK2, lw=1, zorder=1, label=f"seed {s}")
        ax.text(7, lo_y + 0.004, f"\u2193 baseline {base[key]['value']:.2f} (below the axis)", va="bottom", ha="left", fontsize=8.5, color=INK2)
        if key == "F1":
            ax.axhline(hc["F1"]["value"], color=GOOD, lw=1.2, ls="-.")
            ax.text(41.5, hc["F1"]["value"], f"human\n{hc['F1']['value']:.3f}", va="center", ha="left", fontsize=8.5, color=INK2)
        ax.set_xticks([10, 20, 40]); ax.set_xlim(6, 48); ax.set_xlabel("train frames")
        top = max(ev[f"y26s_l12_n{n}_s{s}_val"]["groups"][SUB][key]["ci_frames"][1] for n in (10, 20, 40) for s in (0, 1))
        ax.set_ylim(lo_y, min(1.0, top + 0.03)); ax.set_title(title, loc="left", fontsize=11)
    axes[0].legend(loc="lower right", fontsize=8.5, bbox_to_anchor=(1.0, 0.08))
    fig.suptitle("Learning curve on val (2123, 12 frames, 740 bees): more frames help finding bees a little, not the outlines",
                 x=0.01, y=0.99, ha="left", fontsize=12)
    foot(fig, "Dot = score, bar = 95 % bootstrap interval over frames; hollow / dashed = seed 1. Nested subsets (scripts/27_train_subsets.py), labels v1.2.\n"
              "Human ceiling: 2 val frames re-labelled blind (F1 only, no AP for hand labels). Y axes are zoomed and do not start at 0.")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95)); save(fig, "learning_curve_val.png")

# 4. confidence bins (set m1_prelabel): right / false alarm / ignored, plus share right per bin
if not LC:
    edges = np.round(np.arange(0, 1.0001, 0.05), 2)
    S = np.concatenate([f["score"] for f in frames]); TP = np.concatenate([f["tp"][0] for f in frames])
    IG = np.concatenate([f["ign"] for f in frames]); FP = ~TP & ~IG
    cnt = lambda sel: np.histogram(S[sel], edges)[0]
    c_tp, c_fp, c_ig = cnt(TP), cnt(FP), cnt(IG)
    mid, w = (edges[:-1] + edges[1:]) / 2, 0.05 * 0.86
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    CAP = 80                                                  # linear axis cut; taller bars get their totals written on top
    ax1.bar(mid, np.minimum(c_tp, CAP), w, color=GOOD, label="right (IoU >= 0.5 with a labelled bee)")
    ax1.bar(mid, np.clip(c_fp, 0, np.maximum(CAP - c_tp, 0)), w, bottom=np.minimum(c_tp, CAP), color=CRIT, label="false alarm",
            edgecolor=SURF, linewidth=1)
    cut = [i for i in range(len(mid)) if c_tp[i] + c_fp[i] > CAP]
    for j, i in enumerate(cut):                               # neighbouring labels alternate in height so they never overlap
        ax1.text(mid[i], CAP + 2 + 18 * (j % 2), f"{c_tp[i] + c_fp[i]} ({c_tp[i]} right)", ha="center", va="bottom",
                 fontsize=7.5, color=INK2)
    ax1.set_ylim(0, CAP * 1.45); ax1.set_ylabel(f"scored detections\n(axis cut at {CAP})")
    ax1.legend(loc="upper center", fontsize=8.5, bbox_to_anchor=(0.45, 1.0))
    ax1.set_title(f"Where the confidence threshold cuts: {a.overlay_run} on val", loc="left", fontsize=11)
    share = np.where(c_tp + c_fp > 0, c_tp / np.maximum(c_tp + c_fp, 1), np.nan)
    ax2.plot(mid, share, "-o", color=INK2, ms=5, lw=1.6)
    ax2.set_ylim(0, 1.05); ax2.set_ylabel("share right\n(scored only)"); ax2.set_xlabel("confidence")
    for ax in (ax1, ax2):
        ax.axvline(conf, color=INK, lw=1, ls="--")
    ax1.text(conf + 0.01, CAP * 0.75, f"operating point {conf:.2f}", fontsize=8.5, color=INK)
    foot(fig, f"Bins of 0.05. Not shown: {int(IG.sum())} detections inside crowd / unsure regions (not scored). "
              "Basis for the pre-label thresholds.")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); save(fig, "confidence_val.png")

if a.no_overlays:
    sys.exit()

# 5. overlays: right (green), false alarm (red), missed bee (yellow), ignore regions (grey), ROI (white)
bgr = lambda h: tuple(int(h[i:i + 2], 16) for i in (5, 3, 1))
od = a.out / f"overlays_{a.overlay_run}"
od.mkdir(exist_ok=True)
tiles = []
for f in frames:
    im = f["image"]
    img = cv2.imread(str(ROOT / "data/images_v2" / f"round{im['round']}" / im["file_name"]))
    if img is None:
        sys.exit(f"Stopped: image missing for {im['file_name']}")
    gts = [x for x in anns if x["image_id"] == im["id"]]
    keep = f["score"] >= conf
    found = set(f["gt_id"][keep & f["tp"][0]].tolist())
    canvas = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)    # 2x so 1-px outlines stay visible
    shade = canvas.copy()

    def outline(mask, colour, thick=2, fill=False):
        m = cv2.resize(mask.astype(np.uint8), (canvas.shape[1], canvas.shape[0]), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if fill:
            cv2.drawContours(shade, cs, -1, colour, -1)
        cv2.drawContours(canvas, cs, -1, colour, thick)

    for g in gts:
        if g["iscrowd"]:
            outline(M.decode(g["segmentation"]), bgr(MUTED), 2, fill=True)
    for k in np.nonzero(keep)[0]:
        mk = M.decode(preds[f["dt"][k]]["segmentation"])
        if f["ign"][k]:
            continue                                          # inside an ignore region: shown by the grey region
        outline(mk, bgr(GOOD) if f["tp"][0][k] else bgr(CRIT), 2)
    n_miss = 0
    for g in gts:
        if not g["iscrowd"] and g["id"] not in found:
            outline(M.decode(g["segmentation"]), bgr(WARN), 3); n_miss += 1
    canvas = cv2.addWeighted(shade, 0.35, canvas, 0.65, 0)
    poly = (roi_in_strip(im["rec"]) * 2).astype(np.int32)
    cv2.polylines(canvas, [poly], True, (255, 255, 255), 1, cv2.LINE_AA)
    n_tp, n_fp = int((keep & f["tp"][0]).sum()), int((keep & f["fp"][0]).sum())
    bar = np.full((44, canvas.shape[1], 3), 252, np.uint8)
    txt = f"{im['file_name']}  ({im.get('phase', '')})   right {n_tp}   false alarm {n_fp}   missed {n_miss}   conf >= {conf:.2f}"
    cv2.putText(bar, txt, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (11, 11, 11), 2, cv2.LINE_AA)
    tile = np.vstack([bar, canvas])
    cv2.imwrite(str(od / im["file_name"]), tile)
    tiles.append(tile)
legend = np.full((50, tiles[0].shape[1], 3), 252, np.uint8)
x = 12
for lab, col in [("right", GOOD), ("false alarm", CRIT), ("missed bee", WARN), ("crowd / unsure (ignored)", MUTED),
                 ("landing board ROI", "#ffffff")]:
    cv2.rectangle(legend, (x, 14), (x + 28, 36), bgr(col), -1); cv2.rectangle(legend, (x, 14), (x + 28, 36), (82, 81, 78), 1)
    cv2.putText(legend, lab, (x + 38, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (11, 11, 11), 2, cv2.LINE_AA)
    x += 60 + 16 * len(lab)
sheet = cv2.resize(np.vstack([legend] + tiles), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)   # back to native size
cv2.imwrite(str(od / "contact_sheet.png"), sheet)
print(f"wrote {len(tiles)} overlays + contact_sheet.png to {od.relative_to(ROOT)} (dataset pixels: local only)")
