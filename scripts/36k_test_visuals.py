"""Phase 4 end: visuals of the one-time test (Level 1 frames, Level 3 stays), drawn from the saved result numbers only.

Run:  .venv/bin/python scripts/36k_test_visuals.py
Input:  reports/detector/yolo26/eval/final_test/y26s_l12_n40_s0_test.json, reports/detector/baseline/eval/final_test/
        baseline_l12_test.json (scripts/22_eval_masks.py via 36g --run), reports/test/<clip>__<variant>.json
        (scripts/36_eval_stays.py via 36g --run; T1, T3 = test, V1 = val side by side). Refuses before RUN END in
        reports/test/test_access.log. Reads no frame, no label and no test stay answer: only the scores 36g wrote.
Output: reports/slides/test_level1.png   slide style: AP50 per subgroup, detector vs. baseline (body size)
        reports/slides/test_share.png    slide style: share of lingering arrivals, hand-clicked vs. predicted,
                                                 and lingering F1, per clip (body size)
        reports/slides/station7_test.png slide style: station 7 of slide 3 as one graphic: F1 with chance mark and the
                                          share as an arrow hand-clicked -> measured per clip (val, test 2123, test 2125)
        reports/test/test_overview.png    report style (English): Level 1 AP50 + F1, Level 3 share error per
                                                 variant, F1 and mostly tracked per clip
        (numbers only, no dataset pixels; PNGs under reports/ are git-ignored)

Why these: the Results slide needs "how well" for the two things we built (finding bees, separating passing from
lingering) with honest intervals and n (S.40-44); the baseline sits next to the model (S.30); 2125 is one new setup,
so it is labelled as such, never as "robust". Colours by role (design/README.md): green = our model, baseline grey =
baseline, violet = predicted share of lingering, ink = hand-clicked truth; German text with decimal comma on the slides.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tuersteher import style, testgate  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", type=Path, default=ROOT / "reports/slides", help="slide visuals folder")
ap.add_argument("--variant", default="primary", help="Level-3 result name per clip, <clip>__<variant>.json (default primary = "
                "the frozen P1 test of 25.11.; C3_tau4.4 = the final pipeline of decision 115, scored after the test)")
ap.add_argument("--src", type=Path, default=ROOT / "reports/test", help="folder of the Level-3 results (default reports/test; "
                "decision 115: reports/test/c3_after_test)")
ap.add_argument("--naive", default="", help="station 7: Level-3 result name of the 'track end = stay end' baseline on the "
                "same pieces, <clip>__<naive>.json in --src (e.g. C3_trackend_is_end_tau4.5); drawn as a grey mark on the share axis")
ap.add_argument("--suffix", default="", help="appended to every output file name (e.g. _C3)")
a = ap.parse_args()

log = testgate.LOG.read_text().splitlines() if testgate.LOG.exists() else []
if not any(l.startswith("RUN END") for l in log):
    sys.exit("Stopped: the one-time test has not finished (no RUN END in reports/test/test_access.log)")

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C = style.C
L1 = {"det": json.loads((ROOT / "reports/detector/yolo26/eval/final_test/y26s_l12_n40_s0_test.json").read_text()),
      "base": json.loads((ROOT / "reports/detector/baseline/eval/final_test/baseline_l12_test.json").read_text())}
TEST = ROOT / "reports/test"
L3 = {p.stem.replace(f"__{a.variant}", "__primary"): json.loads(p.read_text()) for p in a.src.glob(f"*__{a.variant}.json")}
GROUPS = [("2123 sunny", "2123 sonnig"), ("2123 even", "2123 gleichmäßig"), ("2125", "2125 (neue Aufnahme)")]
CLIPS = [("V1", "V1 Validierung 2123"), ("T1", "T1 Test 2123"), ("T3", "T3 Test 2125")]


def save(fig, path, transparent):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, transparent=transparent)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def m(model, group, key):
    g = L1[model]["groups"][group][key]
    return g["value"], g["ci_frames"][0], g["ci_frames"][1]


# ---------------------------------------------------------------- slide (1): Level 1 AP50 per subgroup
style.use("slide")
fig, ax = plt.subplots(figsize=style.cm(*style.BODY_CM))
style.comma(ax)
n = len(GROUPS)
for r, (g, lab) in enumerate(GROUPS):
    y = n - 1 - r
    for model, col, dy in (("det", "green", 0.17), ("base", "baseline", -0.17)):
        v, lo, hi = m(model, g, "AP50")
        style.ci(ax, y + dy, v, lo, hi, color=col)
        ax.text(max(hi, v) + 0.035, y + dy, style.de(v, 2), va="center", ha="left", color=C[col], fontweight=600)
    grp = L1["det"]["groups"][g]
    ax.text(-0.02, y, f"{lab}\n{grp['bees']} Bienen, {grp['frames']} Bilder", ha="right", va="center", color=C["ink"],
            transform=ax.get_yaxis_transform(), linespacing=1.3)
ax.set_xlim(0, 1.12); ax.set_ylim(-0.6, n - 0.4); ax.set_yticks([]); ax.grid(axis="y", visible=False)
ax.spines["left"].set_visible(False)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xlabel("AP50 der Masken →")
tr = ax.get_yaxis_transform()
ax.text(0.0, n - 0.35, "unser Modell", color=C["green"], fontweight=600, ha="left", va="bottom", transform=ax.transData)
ax.text(0.42, n - 0.35, "Baseline ohne Lernen", color=C["baseline"], fontweight=600, ha="left", va="bottom", transform=ax.transData)
fig.subplots_adjust(left=0.36, right=0.97, top=0.88, bottom=0.36)
fig.text(0.01, 0.015, "Testsatz, einmal ausgewertet; 95 %-Intervall über Bilder;\n2125 ist eine einzige neue Aufnahme",
         color=C["ink-2"], ha="left", va="bottom")
save(fig, a.out / f"test_level1{a.suffix}.png", transparent=True)

# ---------------------------------------------------------------- slide (2): share of lingering arrivals + lingering F1 per clip
fig, (axs, axf) = plt.subplots(1, 2, figsize=style.cm(*style.BODY_CM), sharey=True,
                               gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.10))
for ax in (axs, axf):
    style.comma(ax)
n = len(CLIPS)
for r, (clip, lab) in enumerate(CLIPS):
    y = n - 1 - r
    d = L3[f"{clip}__primary"]; ci = d["ci95"]
    style.ci(axs, y + 0.17, d["km_known_true"], *ci["km_known_true"], color="ink", filled=False)
    style.ci(axs, y - 0.17, d["km_known_pred"], *ci["km_known_pred"], color="violet")
    for val, hi, dy, col in ((d["km_known_true"], ci["km_known_true"][1], 0.17, "ink"),
                             (d["km_known_pred"], ci["km_known_pred"][1], -0.17, "violet")):
        axs.text(max(hi, val) + 0.03, y + dy, style.pct(val), va="center", ha="left", color=C[col], fontweight=600)
    style.ci(axf, y, d["F1"], *ci["F1"], color="green")
    axf.text(max(ci["F1"][1], d["F1"]) + 0.04, y, style.de(d["F1"], 2), va="center", ha="left", color=C["green"], fontweight=600)
    axs.text(-0.03, y, f"{lab}\n{d['km_known_n_true']} / {d['km_known_n_pred']} Ankünfte",
             ha="right", va="center", color=C["ink"], transform=axs.get_yaxis_transform(), linespacing=1.3)
axs.set_xlim(0, 1.15); axs.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0 %", "25 %", "50 %", "75 %", "100 %"])
axf.set_xlim(0, 1.15); axf.set_xticks([0, 0.5, 1.0])
for ax in (axs, axf):
    ax.set_ylim(-0.6, n - 0.4); ax.set_yticks([]); ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False)
axs.set_xlabel("Anteil verweilt (> τ) →"); axf.set_xlabel("Verweil-F1 →")
axs.text(0.0, n - 0.35, "von Hand", color=C["ink"], fontweight=600, ha="left", va="bottom")
axs.text(0.42, n - 0.35, "gemessen", color=C["violet"], fontweight=600, ha="left", va="bottom")
fig.subplots_adjust(left=0.30, right=0.98, top=0.88, bottom=0.37)
tau_s = style.de(L3["T1__primary"]["tau"], 1).replace(",0", "")
fig.text(0.01, 0.015, f"τ = {tau_s} s, Ankünfte > 0,25 s, Kaplan–Meier (verloren = zensiert);\n"
         "95 %-Intervall über Aufenthalte; Test 60 s, Validierung 30 s",
         color=C["ink-2"], ha="left", va="bottom")
save(fig, a.out / f"test_share{a.suffix}.png", transparent=True)

# ---------------------------------------------------------------- report figure (English, analysis style)
style.use("report")
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), gridspec_kw=dict(width_ratios=[1.1, 1.3, 1.0], wspace=0.55))
ax = axes[0]                                                    # Level 1: AP50 and F1, detector vs baseline
rows = [(g, k) for g, _ in GROUPS + [("2123 all", "")] for k in ("AP50", "F1")]
for i, (g, k) in enumerate(rows):
    y = len(rows) - 1 - i
    for model, col, dy in (("det", "green", 0.15), ("base", "baseline", -0.15)):
        style.ci(ax, y + dy, *m(model, g, k), color=col)
    ax.text(-0.03, y, f"{g}  {k}", ha="right", va="center", transform=ax.get_yaxis_transform(), color=C["ink"])
ax.set_yticks([]); ax.set_xlim(0, 1.02); ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False)
gd, gb = L1["det"]["gap_2123_minus_2125"]["AP50"], L1["base"]["gap_2123_minus_2125"]["AP50"]
ax.set_title(f"Level 1 test frames (green = detector v1, grey = baseline)\nAP50 gap 2123 - 2125: detector "
             f"{gd['value']:+.3f} [{gd['ci_frames'][0]:+.3f}, {gd['ci_frames'][1]:+.3f}],\nbaseline {gb['value']:+.3f} "
             f"[{gb['ci_frames'][0]:+.3f}, {gb['ci_frames'][1]:+.3f}]", fontsize=9)
ax.set_xlabel("score at the val operating point (F1) / AP50")

ax = axes[1]                                                    # Level 3: arrivals share error per clip and variant
VAR = [("primary", "ink"), ("no_click_lag", "ink-2"), ("lost_ended", "baseline"), ("no_bee_scale", "muted")]
lab_rows = []
for clip, _ in CLIPS:
    for v, col in VAR:
        if f"{clip}__{v}" in L3:
            lab_rows.append((clip, v, col))
for i, (clip, v, col) in enumerate(lab_rows):
    y = len(lab_rows) - 1 - i
    d = L3[f"{clip}__{v}"]
    style.ci(ax, y, d["km_known_diff"], *d["ci95"]["km_known_diff"], color=col, filled=v == "primary")
    ax.text(-0.03, y, f"{clip} {v.replace('_', ' ')}", ha="right", va="center", transform=ax.get_yaxis_transform(),
            color=C["ink"], fontweight=600 if v == "primary" else 400)
ax.axvline(0, color=C["ink"], lw=style.pt("stroke-hair"))
ax.set_yticks([]); ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False); ax.set_xlim(-0.6, 0.7)
ax.set_title(f"Level 3: share of lingering arrivals,\npredicted - hand-clicked (tau {L3['T1__primary']['tau']:g} s, > 0.25 s)", fontsize=9)
ax.set_xlabel("share error [95 % cluster bootstrap over stays]")

ax = axes[2]                                                    # Level 3: F1 and mostly tracked per clip
for i, (clip, _) in enumerate(CLIPS):
    y = len(CLIPS) - 1 - i
    d = L3[f"{clip}__primary"]
    style.ci(ax, y + 0.12, d["F1"], *d["ci95"]["F1"], color="green")
    ax.plot([d["mostly_tracked_tiou50"]], [y - 0.12], "s", ms=7, color=C["ink-2"])
    ax.text(-0.03, y, f"{clip} (n {d['n_gt']})", ha="right", va="center", transform=ax.get_yaxis_transform(), color=C["ink"])
ax.set_yticks([]); ax.set_xlim(0, 1); ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False)
ax.set_title("Level 3: lingering F1 (dot, 95 %)\nand mostly tracked (square), primary", fontsize=9)
ax.set_xlabel("score")
fig.subplots_adjust(left=0.10, right=0.98, top=0.78, bottom=0.14)
save(fig, TEST / f"test_overview{a.suffix}.png", transparent=False)

# ---------------------------------------------------------------- slide (3): station 7 as one graphic (slide 3, story side)
# per clip: lingering F1 with the F1 of the trivial guess "every bee lingers" (2p / (1 + p), p = prevalence; the
# prevalence itself is the chance level of AP, not of F1), and the share as an arrow from the hand-clicked value (hollow, ink) to the
# measured value (violet), labelled with the error in points; one row per clip, val first. Sized for the station-7 slot
# of slide 3 (19.9 x 4.4 cm); the legend sits in the slide's caption line, not in the image.
style.use("slide")
fig, (axf, axs) = plt.subplots(1, 2, figsize=style.cm(style.BODY_CM[0], 4.4), sharey=True,
                               gridspec_kw=dict(width_ratios=[1, 1.3], wspace=0.28))
rows = [("V1", "Val 2123"), ("T1", "Test 2123"), ("T3", "Test 2125 neu")]
n = len(rows)
style.comma(axf)
for r, (clip, lab) in enumerate(rows):
    y = n - 1 - r
    d = L3[f"{clip}__primary"]; ci_ = d["ci95"]
    style.ci(axf, y, d["F1"], *ci_["F1"], color="green")
    f1_all = 2 * d["prevalence"] / (1 + d["prevalence"])     # F1 of "every bee lingers" (recall 1, precision = prevalence)
    axf.plot([f1_all] * 2, [y - 0.28, y + 0.28], color=C["muted"], lw=style.pt("stroke-hair") * 2)
    axf.text(ci_["F1"][1] + 0.05, y, style.de(d["F1"], 2), ha="left", va="center", color=C["green"], fontweight=600)
    t, p = d["km_known_true"], d["km_known_pred"]
    axs.annotate("", xy=(p, y), xytext=(t, y), arrowprops=dict(arrowstyle="-|>", color=C["violet"], lw=2.5,
                                                               shrinkA=9, shrinkB=7, mutation_scale=16))
    axs.plot([t], [y], "o", ms=13, mfc=C["paper"], mec=C["ink"], mew=2.5, zorder=4)
    axs.plot([p], [y], "o", ms=13, color=C["violet"], zorder=4)
    if a.naive:                                              # same pieces, every track end counted as leaving
        nv = json.loads((a.src / f"{clip}__{a.naive}.json").read_text())["km_known_pred"]
        axs.plot([nv] * 2, [y - 0.28, y + 0.28], color=C["muted"], lw=style.pt("stroke-hair") * 2)
    axs.text(1.03, y, f"{(p - t) * 100:+.0f}".replace("-", "−"), ha="left", va="center", color=C["ink"], fontweight=600,
             transform=axs.get_yaxis_transform())
    axf.text(-0.05, y, f"{lab} ({d['n_gt']})", ha="right", va="center", color=C["ink"], transform=axf.get_yaxis_transform())
vals_ = [L3[f"{c}__primary"][k] for c, _ in rows for k in ("km_known_true", "km_known_pred")]
if a.naive:
    vals_ += [json.loads((a.src / f"{c}__{a.naive}.json").read_text())["km_known_pred"] for c, _ in rows]
lo_ = max(0.0, np.floor(min(vals_) * 10 - 0.5) / 10); hi_ = min(1.0, np.ceil(max(vals_) * 10 + 0.3) / 10)   # data range
step_ = 0.1 if hi_ - lo_ <= 0.35 else (0.2 if hi_ - lo_ <= 0.6 else 0.25)                       # readable ticks
ticks_ = [t_ for t_ in np.arange(0, 1.01, step_) if lo_ <= t_ + 1e-9 and t_ <= hi_ + 1e-9]
axf.set_xlim(0, 1.2); axs.set_xlim(lo_, hi_ + 0.05)
axf.set_xticks([0, 0.5, 1]); axs.set_xticks(ticks_, [f"{t_ * 100:.0f} %" for t_ in ticks_])
for ax in (axf, axs):
    ax.set_ylim(-0.5, n - 0.5); ax.set_yticks([]); ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", pad=2)
axf.set_title("F1 verweilen", color=C["green"], fontweight=600, loc="left", fontsize=16, pad=4)
axs.set_title("Anteil verweilt", color=C["violet"], fontweight=600, loc="left", fontsize=16, pad=4)
fig.subplots_adjust(left=0.29, right=0.92, top=0.84, bottom=0.17)
# legend for the slide caption: "Strich: dieselben Spurstücke naiv (F1: jedes Stück ‚verweilt‘; Anteil: Spurende = Ende);
# Pfeil: von Hand → gemessen; Zahl: Fehler in Punkten"
save(fig, a.out / f"station7_test{a.suffix}.png", transparent=True)
