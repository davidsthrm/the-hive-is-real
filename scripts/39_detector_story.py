"""Phase 4 side track: how the detector was chosen - speed of every candidate, and the selection path as one figure.

Run:  .venv/bin/python scripts/39_detector_story.py --measure            measure CPU speed (train + val frames, never test), then draw
      .venv/bin/python scripts/39_detector_story.py                      only redraw from the saved speed files
Input:  data/models/<session>/<run>/weights/best.pt (seed-0 run of every fine-tuned candidate)
        data/images_v2/round<N>/<frame>.png, frame list from data/converted/v1.2_round12_img2/coco/{train,val}.json
        reports/models/**/eval/**/<run>_val.json  (Level-1 scores from scripts/22_eval_masks.py, for the accuracy axis)
Output: reports/phase4/speed/speed_t<threads>.json + speed.md      latency p50 / p90 / p99 per model (numbers only, safe for Git)
        reports/phase4/speed/accuracy_vs_speed.png                F1 vs. CPU time per frame (git-ignored)
        reports/phase4/comparison/selection_path_val.png          the selection story: baseline -> no labels -> few labels
                                                                   -> other designs -> choice, against the human ceiling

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
