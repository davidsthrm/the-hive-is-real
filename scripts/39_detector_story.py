"""Phase 4 side track: how the detector was chosen - speed of every candidate, and the selection path as one figure.

Run:  .venv/bin/python scripts/39_detector_story.py --measure            measure CPU speed (train + val frames, never test), then draw
      .venv/bin/python scripts/39_detector_story.py                      only redraw from the saved speed files
      .venv/bin/python scripts/39_detector_story.py --visuals            also draw the slide visuals (no titles, no footnotes)
Input:  data/models/<session>/<run>/weights/best.pt (seed-0 run of every fine-tuned candidate)
        data/images_v2/round<N>/<frame>.png, frame list from data/converted/v1.2_round12_img2/coco/{train,val}.json
        reports/models/**/eval/**/<run>_val.json  (Level-1 scores from scripts/22_eval_masks.py, for the accuracy axis)
Output: reports/phase4/speed/speed_t<threads>.json + speed.md      latency p50 / p90 / p99 per model (numbers only, safe for Git)
        reports/phase4/speed/accuracy_vs_speed.png                F1 vs. CPU time per frame (git-ignored)
        reports/phase4/comparison/selection_path_val.png          the selection story: baseline -> no labels -> few labels
                                                                   -> other designs -> choice, against the human ceiling
        reports/phase4/visuals/*.png  (--visuals) candidates for the slides, one bee look (honey = our models), English,
                                      no title or footnote (the slide carries them): selection_path_hex, duel_labels_vs_sam3,
                                      all_models_tied, cost_per_frame, pipeline

Why this way:
- Speed is measured like detector v1 in scripts/31_detect_video.py (same predict settings: 1088 px, conf 0.05, retina
  masks, batch 1, CPU), as a distribution (p50 / p90 / p99, lecture S.39-41), with hardware and thread count stated.
- The models take turns frame by frame in a random order, so background load on the Mac hits all of them equally:
  the ranking is fair even when absolute times are a bit pessimistic.
- Train and val frames only (52): inference speed needs no labels, and the test frames stay untouched (decision 66).
- Reads saved score files for accuracy, never re-scores: redrawing never changes a number.
"""
import argparse
import json
import platform
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--measure", action="store_true", help="measure speed (else only redraw from saved files)")
ap.add_argument("--threads", type=int, default=4, help="CPU threads for torch (default 4). Note: on the M4 Pro, 1 and 4 threads "
                "gave the same times (18.11.), so this is no small-device proxy")
ap.add_argument("--repeats", type=int, default=3, help="passes over the 52 frames (default 3)")
ap.add_argument("--visuals", action="store_true", help="also draw the slide visuals into reports/phase4/visuals/")
a = ap.parse_args()

CANDS = [  # key, label, run folder (seed 0), score stems (both seeds)
    ("26n", "YOLO26n-seg", "session3/y26n_grey_l12_n40_s0", "y26n_grey_l12_n40"),
    ("26s", "YOLO26s-seg (v1)", "session2/y26s_l12_n40_s0", "y26s_l12_n40"),
    ("26m", "YOLO26m-seg", "session3/y26m_grey_l12_n40_s0", "y26m_grey_l12_n40"),
    ("11s", "YOLO11s-seg", "session3/y11s_grey_l12_n40_s0", "y11s_grey_l12_n40"),
    ("8s", "YOLOv8s-seg", "session3/y8s_grey_l12_n40_s0", "y8s_grey_l12_n40"),
]
OUT = ROOT / "reports/phase4/speed"
OUT.mkdir(parents=True, exist_ok=True)
J = lambda p: json.loads(Path(p).read_text())
q = lambda xs, p: sorted(xs)[min(len(xs) - 1, max(0, int(round(p / 100 * len(xs) + 0.5)) - 1))]   # pq = min{t: #(<=t) >= q/100 n}

if a.measure:
    import torch
    import ultralytics
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    torch.set_num_threads(a.threads)
    frames = []
    for sp in ("train", "val"):
        for im in J(ROOT / f"data/converted/v1.2_round12_img2/coco/{sp}.json")["images"]:
            frames.append(ROOT / f"data/images_v2/round{im['round']}/{im['file_name']}")
    import cv2
    imgs = [cv2.imread(str(f)) for f in frames]
    assert all(i is not None for i in imgs), "missing frame"
    args = dict(imgsz=1088, conf=0.05, iou=0.7, max_det=300, nms=None, retina_masks=True, agnostic_nms=False,
                device="cpu", batch=1, verbose=False, save=False)       # = scripts/31_detect_video.py
    models = {k: YOLO(str(ROOT / "data/models" / run / "weights/best.pt")) for k, _, run, _ in CANDS}
    for m in models.values():                                            # warm-up
        for im in imgs[:3]:
            m.predict(im, **args)
    t = {k: [] for k in models}
    parts = {k: [] for k in models}                                      # Ultralytics' own split: pre / network / post (ms)
    rng = random.Random(0)
    for _ in range(a.repeats):
        for im in imgs:
            order = list(models); rng.shuffle(order)
            for k in order:
                t0 = time.perf_counter(); r = models[k].predict(im, **args)[0]; t[k].append(time.perf_counter() - t0)
                parts[k].append(r.speed)
    res = {"date": time.strftime("%Y-%m-%d %H:%M"), "hardware": f"{platform.processor() or platform.machine()} "
           f"({__import__('subprocess').run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip()})",
           "threads": a.threads, "batch": 1, "frames": len(imgs), "repeats": a.repeats, "n": len(imgs) * a.repeats,
           "ultralytics": ultralytics.__version__, "torch": torch.__version__, "predict_args": args,
           "note": "models interleaved per frame in random order; other jobs on the Mac may have been running",
           "models": {k: {"p50": q(v, 50), "p90": q(v, 90), "p99": q(v, 99),
                          "params_m": sum(p.numel() for p in models[k].model.parameters()) / 1e6,
                          "median_ms": {x: q([d[x] for d in parts[k]], 50) for x in ("preprocess", "inference", "postprocess")}}
                      for k, v in t.items()}}
    (OUT / f"speed_t{a.threads}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["models"], indent=1))

# ---------- accuracy from the saved score files
allfound = {p.stem: p for p in (ROOT / "reports/models").glob("**/eval/**/*_val.json") if not any(x.startswith("archive") for x in p.parts)}
SUB = "2123 all"


def acc(stem, k="F1"):
    """Mean and seed range of a metric (stem without _s<seed>; single files given with their full stem)."""
    names = [f"{stem}_val"] if f"{stem}_val" in allfound else [f"{stem}_s{s}_val" for s in (0, 1)]
    v = [J(allfound[n])["groups"][SUB][k]["value"] for n in names]
    return sum(v) / len(v), min(v), max(v)


import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
COL = {"no learning": "#6f6e69", "fine-tuned": "#2a78d6", "other data only": "#2e8b8b", "zero-shot": "#eb6834", "human": "#0ca30c"}
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False})
human = J(allfound["human_ceiling_selfcheck_l12_val"])["groups"][SUB]["F1"]["value"]

# ---------- speed table + chart
speeds = {int(p.stem.split("_t")[1]): J(p) for p in OUT.glob("speed_t*.json")}
if speeds:
    VIDEO_FRAMES = 96 * 1800          # 96 sequences x 1,800 frames = the 48 min of video in the dataset
    DAY_FRAMES = 12 * 3600 * 59.94    # one 12-h day of daylight at 59.94 fps (beekeeper scale, S.60)
    L = ["# Detector speed (CPU, batch 1)", "", "Written by `scripts/39_detector_story.py`. Same predict settings as `scripts/31_detect_video.py` "
         "(1088 px, retina masks, conf 0.05). Wall time per frame incl. pre- and post-processing; models interleaved per frame in random order. "
         "Accuracy = val F1 / AP50, mean of 2 seeds (seed range in brackets). Video hours: CPU hours to process every frame. "
         "Network / masks: Ultralytics' own split of the time (median ms): the network itself vs. post-processing (full-resolution "
         "masks for ~60 bees), which costs the same for every model.", ""]
    for th, s in sorted(speeds.items()):
        L += [f"## {th} thread(s): {s['hardware']}, n = {s['n']} frames per model ({s['frames']} frames x {s['repeats']}), {s['date']}", "",
              "| model | params (M) | p50 s | p90 s | p99 s | network / masks ms | F1 val | AP50 val | CPU h for our 48 min | CPU h per 12-h day |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k, lbl, _, stem in CANDS:
            m = s["models"][k]; f1 = acc(stem); ap50 = acc(stem, "AP50")
            md = m.get("median_ms", {})
            L.append(f"| {lbl} | {m['params_m']:.1f} | {m['p50']:.3f} | {m['p90']:.3f} | {m['p99']:.3f} | "
                     f"{md.get('inference', float('nan')):.0f} / {md.get('postprocess', float('nan')):.0f} | {f1[0]:.3f} ({f1[1]:.3f}–{f1[2]:.3f}) | "
                     f"{ap50[0]:.3f} ({ap50[1]:.3f}–{ap50[2]:.3f}) | {VIDEO_FRAMES * m['p50'] / 3600:.1f} | {DAY_FRAMES * m['p50'] / 3600:.0f} |")
        L.append("")
    (OUT / "speed.md").write_text("\n".join(L))
    th = 4 if 4 in speeds else min(speeds)
    s = speeds[th]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.axhline(human, color=COL["human"], lw=1.2, ls="-.")
    ax.text(0.99, human + 0.0012, f"human re-label {human:.3f}", transform=ax.get_yaxis_transform(), ha="right", fontsize=8.5, color=INK2)
    for k, lbl, _, stem in CANDS:
        m = s["models"][k]; f1 = acc(stem)
        x = m["p50"] * 1000
        ax.plot([m["p50"] * 1000, m["p90"] * 1000], [f1[0]] * 2, color=COL["fine-tuned"], lw=1, alpha=0.5)
        ax.plot([x, x], [f1[1], f1[2]], color=COL["fine-tuned"], lw=2)
        ax.plot(x, f1[0], "o", ms=6 + m["params_m"] / 3, color="#184f95" if k == "26s" else COL["fine-tuned"], mec=SURF, zorder=3)
        off = {"11s": (-10, 22, "right"), "26s": (10, -6, "left")}.get(k, (8, -4, "left"))
        ax.annotate(f"{lbl}\n{m['params_m']:.1f} M params", (x, f1[0]), xytext=off[:2], textcoords="offset points", fontsize=8.5, ha=off[2],
                    color=INK if k == "26s" else INK2, va="top", weight="bold" if k == "26s" else "normal")
    ax.set_xlabel(f"CPU time per frame, ms (p50; thin line to p90) - {s['hardware'].split('(')[-1].rstrip(')')}, {th} threads, batch 1")
    ax.set_ylabel("F1 on val (vertical line = range of 2 seeds)")
    ax.set_xlim(0, max(m["p90"] for m in s["models"].values()) * 1000 * 1.25)
    ax.set_ylim(0.935, 0.975)
    fig.suptitle("All candidates find bees equally well; they differ in cost", x=0.01, y=0.99, ha="left", fontsize=12)
    md = {k: s["models"][k].get("median_ms") for k, *_ in CANDS}
    split = (f"Network alone: 26n {md['26n']['inference']:.0f} ms, 26s {md['26s']['inference']:.0f} ms, 26m {md['26m']['inference']:.0f} ms; "
             f"the full-resolution masks add ~{md['26s']['postprocess']:.0f} ms for every model. " if all(md.values()) else "")
    fig.text(0.01, 0.01, f"Val 2123, 12 frames, 740 bees. Speed: n = {s['n']} frames per model (train + val frames), models interleaved. "
             f"Dot size = parameters.\n{split}", fontsize=8, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / "accuracy_vs_speed.png", dpi=200)
    print("wrote", (OUT / "accuracy_vs_speed.png").relative_to(ROOT), "and speed.md")

# ---------- the selection path: one figure, five steps, F1 against the human ceiling
from matplotlib.transforms import blended_transform_factory  # noqa: E402

# (step title, question, [(x, label, stem, kind, label placement)], answer); placement: (dx pt, dy pt, ha) or None = no label
STEPS = [
    ("1  No learning", "Is machine learning\nneeded at all?",
     [(0.0, "baseline\n(background subtraction)", "baseline_l12", "no learning", (0, 10, "center"))],
     "Yes: the hand-built\nbaseline misses too\nmuch (lecture S.30)"),
    ("2  None of our labels", "Can we skip\nlabelling?",
     [(0.9, "SAM 3, text 'bee'\n848 M params", "sam3_text_bee_i1008", "zero-shot", (-9, 0, "right")),
      (1.1, "YOLO26s trained on\n6,644 other-hive frames", "y26s_seg_pre_ext_s0", "other data only", (9, 0, "left")),
      (1.0, "YOLOE-26s", "yoloe26s_text_bee", "zero-shot", None)],
     "No: 10 of our own\nframes beat all of them"),
    ("3  Few own labels", "How many frames\nmust we label?",
     [(1.75, "10", "y26s_l12_n10", "fine-tuned", (0, -12, "center")), (2.0, "20", "y26s_l12_n20", "fine-tuned", (0, -12, "center")),
      (2.25, "40", "y26s_l12_n40", "fine-tuned", (0, -12, "center"))],
     "40, no more: the curve\nis flat, within 0.01\nof the human"),
    ("4  Other designs", "Does another model\nor recipe find more?",
     [(2.65 + 0.1 * j, None, st, "fine-tuned", None) for j, st in enumerate(
         ["y8s_grey_l12_n40", "y11s_grey_l12_n40", "y26n_grey_l12_n40", "y26m_grey_l12_n40",
          "y26s_crowdclass_l12_n40", "y26s_nocrowd_l12_n40", "y26s_noaug_l12_n40", "y26s_seg_ext_l12_n40"])],
     "No: every difference is\nsmaller than the spread\nbetween two seeds (S.44)"),
]
Y0 = 0.70
fig, ax = plt.subplots(figsize=(14, 6.4))
top = blended_transform_factory(ax.transData, ax.transAxes)
ax.axhspan(human - 0.01, human, color=COL["human"], alpha=0.10, lw=0)
ax.axhline(human, color=COL["human"], lw=1.2, ls="-.")
ax.text(-0.55, human + 0.003, f"human labelling the same frames twice: F1 {human:.3f}", fontsize=9, color=INK2, va="bottom")
best = []
for i, (title, qn, pts, ans) in enumerate(STEPS):
    for x, lbl, stem, kd, place in pts:
        m, lo, hi = acc(stem)
        if m < Y0:                                                   # far below the axis: arrow at the bottom
            ax.annotate(f"YOLOE-26s, text 'bee': {m:.3f}  ↓", (x, Y0 + 0.004), ha="center", va="bottom", fontsize=8.5, color=COL[kd])
            continue
        if hi != lo:
            ax.plot([x, x], [lo, hi], color=COL[kd], lw=2)
        ax.plot(x, m, "o", ms=8, color=COL[kd], mec=SURF, zorder=3)
        if place:
            dx, dy, ha = place
            ax.annotate(f"{lbl}: {m:.3f}" if "\n" in lbl else f"{lbl}\n{m:.3f}", (x, m), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va="bottom" if dy > 0 else "top" if dy < 0 else "center", fontsize=8.3, color=INK2)
    best.append((i if i != 2 else 2.25, max(acc(p[2])[0] for p in pts)))
    ax.text(i, 1.16, title, transform=top, ha="center", fontsize=11, weight="bold")
    ax.text(i, 1.12, qn, transform=top, ha="center", va="top", fontsize=9, color=INK2, style="italic")
    ax.text(i, -0.04, ans, transform=top, ha="center", va="top", fontsize=9, color=INK,
            bbox=dict(boxstyle="round,pad=0.45", fc="#f1f0ec", ec=GRID))
v4 = [acc(p[2])[0] for p in STEPS[3][2]]
ax.text(3, min(v4) - 0.012, f"YOLOv8s, YOLO11s, YOLO26n, YOLO26m,\ncrowd class, crowds unmarked, no augmentation,\n"
        f"+ 6,644 other-hive frames:\nF1 {min(v4):.3f}–{max(v4):.3f}", ha="center", va="top", fontsize=8.3, color=INK2)
ax.text(2.0, acc("y26s_l12_n40")[0] - 0.062, "frames labelled by hand", ha="center", fontsize=8.3, color=MUTED)
# step 5: the choice
ax.text(4, 1.16, "5  Choose", transform=top, ha="center", fontsize=11, weight="bold")
ax.text(4, 1.12, "Finding bees is tied:\nwhat decides?", transform=top, ha="center", va="top", fontsize=9, color=INK2, style="italic")
ax.text(4, 0.62, "1. the pipeline needs masks\n   (on-board rule)\n2. the stays: tracking\n   on V1/V2 (Level 3)\n3. then cost: time\n   per frame, size",
        transform=top, ha="center", va="center", fontsize=9.2, color=INK, linespacing=1.3,
        bbox=dict(boxstyle="round,pad=0.6", fc="#e8f0fb", ec=COL["fine-tuned"]))
ax.set_xlim(-0.6, 4.6); ax.set_ylim(Y0, 0.99)
ax.set_xticks([]); ax.grid(axis="x", visible=False)
ax.set_ylabel("F1 on val: share of bees found and right")
ax.spines["bottom"].set_visible(False)
for k_ in ("no learning", "zero-shot", "other data only", "fine-tuned"):
    ax.plot([], [], "o", color=COL[k_], ms=8, label=k_)
ax.legend(loc="lower right", fontsize=8.5, ncol=2)
fig.suptitle("How the detector was chosen: each step answers one question; after step 3 nothing moves any more",
             x=0.01, y=0.99, ha="left", fontsize=12.5)
fig.text(0.01, 0.01, "Val 2123, 12 frames, 740 bees, labels v1.2. Fine-tuned = mean of 2 seeds (vertical line = seed range); bootstrap "
         "intervals in all_models_val.png. Green band = within 0.01 of the human re-label (2 val frames). Axis starts at 0.70.",
         fontsize=8, color=MUTED, ha="left", va="bottom")
fig.subplots_adjust(left=0.06, right=0.99, top=0.80, bottom=0.21)
fig.savefig(ROOT / "reports/phase4/comparison/selection_path_val.png", dpi=200)
print("wrote reports/phase4/comparison/selection_path_val.png")


# ---------- slide visuals (--visuals): one bee look, no titles or footnotes (the slide carries them)
if a.visuals:
    import math
    from matplotlib.patches import FancyArrowPatch, Polygon, RegularPolygon, Ellipse, Rectangle, Wedge
    V = ROOT / "reports/phase4/visuals"
    V.mkdir(parents=True, exist_ok=True)
    # palette (dataviz validator, light, all pairs: PASS; aqua < 3:1 -> every mark is labelled)
    B_SURF, B_INK, B_INK2, B_MUTED, B_GRID = "#fdfbf6", "#1f1a14", "#57514a", "#8a8984", "#ebe6dc"
    HONEY, HONEY_D = "#b86e00", "#8a5200"
    TINT = ["#f7ead2", "#f1d9a8", "#e9c27a", "#d9a03f", HONEY]          # ordinal honey steps, light -> full
    B_COL = {"fine-tuned": HONEY, "zero-shot": "#2a78d6", "other data only": "#1baf7a", "no learning": B_MUTED}
    plt.rcParams.update({"figure.facecolor": B_SURF, "axes.facecolor": B_SURF, "savefig.facecolor": B_SURF, "text.color": B_INK,
                         "axes.labelcolor": B_INK2, "xtick.color": B_INK2, "ytick.color": B_INK2, "axes.edgecolor": B_MUTED,
                         "grid.color": B_GRID})
    f1 = lambda st: acc(st)[0]
    spd = J(OUT / "speed_t4.json")["models"] if (OUT / "speed_t4.json").exists() else None

    def hexagon(ax, x, y, r, fc, ec=B_SURF, lw=3, z=1):
        ax.add_patch(RegularPolygon((x, y), 6, radius=r, orientation=0, fc=fc, ec=ec, lw=lw, zorder=z))

    def save(fig, name):
        fig.savefig(V / f"{name}.png", dpi=250)
        plt.close(fig)
        print("wrote", (V / f"{name}.png").relative_to(ROOT))

    # (1) the selection path as five honeycomb cells
    n10, n40 = f1("y26s_l12_n10"), f1("y26s_l12_n40")
    var = [f1(st) for st in ("y8s_grey_l12_n40", "y11s_grey_l12_n40", "y26n_grey_l12_n40", "y26m_grey_l12_n40", "y26s_crowdclass_l12_n40",
                             "y26s_nocrowd_l12_n40", "y26s_noaug_l12_n40", "y26s_seg_ext_l12_n40")]
    cells = [("1  No learning", "Is machine learning\nneeded at all?", f"{f1('baseline_l12'):.2f}", "the hand-built\nbaseline misses\ntoo much"),
             ("2  None of our labels", "Can we skip\nlabelling?", f"{f1('sam3_text_bee_i1008'):.2f}", "best: SAM 3,\nstill below 10\nof our frames"),
             ("3  Few own labels", "How many frames\nmust we label?", f"{n10:.2f} → {n40:.2f}", "10 → 40 frames,\nthen the curve\nis flat"),
             ("4  Other designs", "Does any model\nfind more bees?", f"{min(var):.2f}–{max(var):.2f}", "8 variants,\nnone beyond\nthe seed spread"),
             ("Detector v1", "YOLO26s-seg,\n40 frames", f"{n40:.3f}", f"human re-label\n{human:.3f}")]
    r = 1.0
    fig, ax = plt.subplots(figsize=(16, 6.4))
    for i, (t, q_, num, ans) in enumerate(cells):
        x = i * math.sqrt(3) * r * 1.02
        last = i == len(cells) - 1
        hexagon(ax, x, 0, r, TINT[i] if not last else HONEY, ec=B_INK if last else B_SURF, lw=2.5 if last else 3)
        ink, ink2 = ("#ffffff", "#fff4e0") if last else (B_INK, B_INK2)
        ax.text(x, 1.62, t, ha="center", va="center", fontsize=12.5, weight="bold", color=B_INK)       # above the cell
        ax.text(x, 1.3, q_, ha="center", va="center", fontsize=10, style="italic", color=B_INK2, linespacing=1.15)
        ax.text(x, 0.08, num, ha="center", va="center", fontsize=22 if len(num) < 8 else 16, weight="bold", color=ink)
        ax.text(x, -0.28, "F1", ha="center", va="center", fontsize=10, color=ink2)
        ax.text(x, -1.35, ans, ha="center", va="center", fontsize=10, color=B_INK, linespacing=1.15)   # below the cell
    ax.set_xlim(-1.0, 4 * math.sqrt(3) * 1.02 + 1.0); ax.set_ylim(-1.75, 1.85); ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, "selection_path_hex")

    # (2) duel: 0 of our frames (SAM 3) vs. 10 of our frames (YOLO26s)
    sam_spf = 1.6
    v1_spf = spd["26s"]["p50"] if spd else 0.10
    sides = [(-1.25, B_COL["zero-shot"], "SAM 3", "foundation model, text prompt 'bee'", "0 of our frames",
              f1("sam3_text_bee_i1008"), "848 M parameters", f"{sam_spf:.1f} s per frame (Mac GPU)"),
             (1.25, HONEY, "YOLO26s-seg", "fine-tuned on our hive", "10 of our frames",
              n10, "11 M parameters", f"{v1_spf:.2f} s per frame (Mac CPU)")]
    fig, ax = plt.subplots(figsize=(11, 6))
    for x, c, name, kind_, frames, v, par, sp in sides:
        hexagon(ax, x, 0, 1.15, c, ec=B_SURF)
        ax.text(x, 0.68, name, ha="center", fontsize=17, weight="bold", color="#ffffff")
        ax.text(x, 0.46, kind_, ha="center", fontsize=9.5, color="#ffffff")
        ax.text(x, 0.08, f"{v:.3f}", ha="center", va="center", fontsize=34, weight="bold", color="#ffffff")
        ax.text(x, -0.22, "F1", ha="center", fontsize=10, color="#ffffff")
        ax.text(x, -0.52, frames, ha="center", fontsize=12, weight="bold", color="#ffffff")
        ax.text(x, -1.42, par, ha="center", fontsize=11, color=B_INK2)
        ax.text(x, -1.62, sp, ha="center", fontsize=11, color=B_INK2)
    ax.text(0, 0.05, "vs", ha="center", va="center", fontsize=16, color=B_MUTED, style="italic")
    ax.set_xlim(-2.7, 2.7); ax.set_ylim(-1.8, 1.3); ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, "duel_labels_vs_sam3")

    # (3) every model on one F1 axis: hexagon dots, one row per kind, the human re-label as the line to reach
    rows_ = [("fine-tuned on our frames", "fine-tuned",
              ["y26s_l12_n10", "y26s_l12_n20", "y8s_grey_l12_n40", "y11s_grey_l12_n40", "y26n_grey_l12_n40", "y26m_grey_l12_n40",
               "y26s_crowdclass_l12_n40", "y26s_nocrowd_l12_n40", "y26s_noaug_l12_n40", "y26s_seg_ext_l12_n40", "y26s_l12_n40"]),
             ("other hives only", "other data only", ["y26s_seg_pre_ext_s0"]),
             ("zero-shot", "zero-shot", ["sam3_text_bee", "sam3_text_bee_i1008", "yoloe26s_text_bee"]),
             ("no learning", "no learning", ["baseline_l12"])]
    NAME = {"y26s_seg_pre_ext_s0": "6,644 frames of other hives", "sam3_text_bee": "SAM 3, 644 px", "sam3_text_bee_i1008": "SAM 3, 1008 px",
            "yoloe26s_text_bee": "YOLOE-26s", "baseline_l12": "background subtraction", "y26s_l12_n40": "detector v1"}
    X0 = 0.74
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.axvline(human, color=B_INK, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(human + 0.002, -0.5, f"human re-label\n{human:.3f}", ha="left", va="bottom", fontsize=10, color=B_INK2)
    for yi, (lbl, kd, stems) in enumerate(rows_):
        y = len(rows_) - 1 - yi
        placed = []
        for st in sorted(stems, key=f1):
            v = f1(st)
            if v < X0:
                ax.annotate(f"← {NAME.get(st, st)} {v:.2f}", (X0 + 0.002, y), va="center", fontsize=9.5, color=B_INK2)
                continue
            dy = 0.0
            while any(abs(v - pv) < 0.0035 and abs(dy - pdy) < 0.2 for pv, pdy in placed):   # small honeycomb swarm
                dy = -dy + 0.22 if dy <= 0 else -dy
            placed.append((v, dy))
            v1_ = st == "y26s_l12_n40"
            ax.plot(v, y + dy, marker="h", ms=17 if v1_ else 13, color=HONEY_D if v1_ else B_COL[kd], mec=B_INK if v1_ else B_SURF,
                    mew=1.6 if v1_ else 1.2, zorder=3)
            if st in NAME and st != "yoloe26s_text_bee":
                off = {"y26s_l12_n40": (-14, 0, "right", "center"), "sam3_text_bee": (0, 14, "center", "bottom")}.get(st, (0, -14, "center", "top"))
                ax.annotate(NAME[st], (v, y + dy), xytext=off[:2], textcoords="offset points", ha=off[2], va=off[3], fontsize=9.5,
                            color=B_INK if v1_ else B_INK2, weight="bold" if v1_ else "normal")
    ax.set_yticks(range(len(rows_)), [r_[0] for r_ in rows_][::-1], fontsize=11)
    ax.set_xlim(X0, 0.985); ax.set_ylim(-0.6, len(rows_) - 0.2)
    ax.set_xlabel("F1 on val: share of bees found and right", fontsize=10.5)
    for sp_ in ("top", "right", "left"):
        ax.spines[sp_].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.grid(axis="x", lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "all_models_tied")

    # (4) cost per frame: network vs. masks, stacked
    if spd:
        order = sorted(CANDS, key=lambda c: spd[c[0]]["p50"])
        fig, ax = plt.subplots(figsize=(10, 4.2))
        for y, (k, lbl, _, _) in enumerate(order[::-1]):
            md = spd[k]["median_ms"]
            net, msk = md["inference"], md["postprocess"] + md["preprocess"]
            ax.barh(y, net, color=HONEY_D if k == "26s" else HONEY, height=0.56, edgecolor=B_SURF, lw=2)
            ax.barh(y, msk, left=net, color="#bdb7ad", height=0.56, edgecolor=B_SURF, lw=2)
            ax.text(net + msk + 3, y, f"{spd[k]['p50'] * 1000:.0f} ms", va="center", fontsize=10.5, color=B_INK, weight="bold" if k == "26s" else "normal")
        ax.set_yticks(range(len(order)), [f"{c[1].replace(' (v1)', ' = v1')}  ·  {spd[c[0]]['params_m']:.0f} M" for c in order[::-1]], fontsize=10.5)
        ax.set_xlabel("CPU time per frame, ms (median; Mac M4 Pro, batch 1)", fontsize=10.5)
        for sp_ in ("top", "right", "left"):
            ax.spines[sp_].set_visible(False)
        ax.tick_params(axis="y", length=0); ax.grid(axis="x", lw=0.8); ax.set_axisbelow(True)
        ax.set_xlim(0, max(spd[k]["p50"] for k in spd) * 1000 * 1.15)
        ax.legend(handles=[Rectangle((0, 0), 1, 1, color=HONEY), Rectangle((0, 0), 1, 1, color="#bdb7ad")],
                  labels=["network", "full-resolution masks (same for every model)"], loc="lower left", bbox_to_anchor=(0, 1.0),
                  ncol=2, frameon=False, fontsize=10)
        fig.tight_layout()
        save(fig, "cost_per_frame")

    # (5) the pipeline in five cells, drawn glyphs only (no dataset pixels)
    fig, ax = plt.subplots(figsize=(16, 4.4))
    steps_ = ["Video\n59.94 fps", "Detect\none mask per bee", "Track\nthe same bee over time", "Stay\ntime on the board",
              "Share\nof lingering bees"]
    gx = [i * 3.3 for i in range(5)]
    for i, (x, t) in enumerate(zip(gx, steps_)):
        hexagon(ax, x, 0, 1.05, TINT[1] if i < 4 else HONEY, ec=B_SURF)
        head, sub = t.split("\n")
        ax.text(x, -1.35, head, ha="center", fontsize=14, weight="bold", color=B_INK)
        ax.text(x, -1.68, sub, ha="center", fontsize=10.5, color=B_INK2)
        if i < 4:
            ax.add_patch(FancyArrowPatch((x + 1.05, 0), (gx[i + 1] - 1.05, 0), arrowstyle="-|>", mutation_scale=18, color=B_MUTED, lw=1.6))
    x = gx[0]                                                          # film frame
    ax.add_patch(Rectangle((x - 0.55, -0.38), 1.1, 0.76, fc=B_SURF, ec=B_INK, lw=1.8))
    for k in range(5):
        ax.add_patch(Rectangle((x - 0.5 + k * 0.22, 0.26), 0.1, 0.07, fc=B_INK, lw=0))
        ax.add_patch(Rectangle((x - 0.5 + k * 0.22, -0.33), 0.1, 0.07, fc=B_INK, lw=0))
    x = gx[1]                                                          # bee masks
    for (dx, dy, ang) in ((-0.25, 0.12, 25), (0.28, -0.1, -35)):
        ax.add_patch(Ellipse((x + dx, dy), 0.5, 0.24, angle=ang, fc=HONEY, ec=B_INK, lw=1.6))
        for sx in (-0.06, 0.06):
            ax.add_patch(Ellipse((x + dx + sx * math.cos(math.radians(ang)), dy + sx * math.sin(math.radians(ang))), 0.04, 0.22,
                                 angle=ang, fc=B_INK, lw=0))
    x = gx[2]                                                          # track
    tt = [i / 10 for i in range(11)]
    px_ = [x - 0.6 + 1.2 * t_ for t_ in tt]; py_ = [0.35 * math.sin(3.2 * t_) - 0.1 for t_ in tt]
    ax.plot(px_, py_, color=B_INK, lw=1.6, ls=(0, (2, 2)))
    ax.plot(px_[::2], py_[::2], "o", ms=5, color=HONEY_D)
    ax.plot(px_[-1], py_[-1], marker="h", ms=14, color=HONEY, mec=B_INK, mew=1.4)
    x = gx[3]                                                          # stays on a time line
    ax.plot([x - 0.62, x + 0.62], [-0.38, -0.38], color=B_INK, lw=1.4)
    for (s0, s1, yy, c) in ((-0.55, -0.35, 0.28, B_MUTED), (-0.4, 0.5, 0.06, HONEY_D), (-0.1, 0.05, -0.16, B_MUTED)):
        ax.add_patch(Rectangle((x + s0, yy - 0.06), s1 - s0, 0.12, fc=c, lw=0))
    x = gx[4]                                                          # share
    ax.add_patch(Wedge((x, 0), 0.55, 90, 90 + 360 * 0.35, width=0.2, fc="#ffffff", lw=0))
    ax.add_patch(Wedge((x, 0), 0.55, 90 + 360 * 0.35, 450, width=0.2, fc=B_INK, lw=0))
    ax.text(x, 0, "τ", ha="center", va="center", fontsize=17, color="#ffffff", weight="bold")
    ax.set_xlim(-1.3, gx[-1] + 1.3); ax.set_ylim(-1.95, 1.15); ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, "pipeline")
