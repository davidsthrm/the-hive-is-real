"""Phase 4 slide visuals for tracking, in the design system "Die Türsteher" (design/README.md, decisions 94-97).

Run:  .venv/bin/python scripts/36j_tracking_visuals.py
Input:  reports/phase4/final_race/*.json + boot/*.json (scripts/36i_final_race.py), reports/phase4/level3/journey.json
Output: reports/phase4/visuals/race_final.png        final race: every candidate against P1 (paired), body size
        reports/phase4/visuals/journey_numberline.png  all tracking attempts on one number line, body size
        (numbers only, no dataset pixels; PNGs under reports/ are git-ignored)

Why these two: the Results slide needs one picture that says "nothing beats P1, and by how little" with honest intervals
(paired differences, so the shared crowd noise cancels), and the Discussion needs the whole path in one line: where we
started, where P1 is, how far the ceilings are. Colours by role only: green = our pipeline (P1), ink-2 = the other
candidates, rule/paper-2 bands for the ceilings; German text, decimal comma, 16 pt minimum (slide size).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tuersteher import style  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", type=Path, default=ROOT / "reports/phase4/visuals")
a = ap.parse_args()

import matplotlib.pyplot as plt  # noqa: E402

style.use("slide")
RACE = ROOT / "reports/phase4/final_race"
C = style.C


def save(fig, name):
    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / name, dpi=300)
    print(f"wrote {(a.out / name).relative_to(ROOT)}")


def pctl(x):
    x = np.asarray(x, float)
    return float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))


# ---------------------------------------------------------------- (1) final race
rows = [  # (label, [(file, filled)]) top to bottom
    ("P1", [("P1", True)]),
    ("+ Verknüpfung", [("P1_link", True)]),
    ("+ Identität ●○", [("P1_id_s0", True), ("P1_id_s1", False)]),
    ("CoTracker3 Punkt", [("cot_point", True)]),
    ("CoTracker3 Bewegung", [("cot_match", True)]),
    ("Eigener Tracker", [("P2", True)]),
]
ref = json.loads((RACE / "boot/P1.json").read_text())
ref_pt = json.loads((RACE / "P1.json").read_text())
fig, (axf, axs) = plt.subplots(1, 2, figsize=style.cm(*style.BODY_CM), sharey=True, gridspec_kw=dict(wspace=0.08))
for ax in (axf, axs):
    style.comma(ax)
n = len(rows)
for r, (label, items) in enumerate(rows):
    y = n - 1 - r
    for k, (name, filled) in enumerate(items):
        d = json.loads((RACE / f"{name}.json").read_text()); b = json.loads((RACE / "boot" / f"{name}.json").read_text())
        col = "green" if name == "P1" else "ink-2"
        dy = 0.0 if len(items) == 1 else (0.17 if k == 0 else -0.17)
        dF1 = np.array(b["F1"]) - np.array(ref["F1"])
        v = d["F1"] - ref_pt["F1"]
        lo, hi = pctl(dF1)
        style.ci(axf, y + dy, v, lo, hi, color=col, filled=filled)
        # share: improvement of the absolute headline share error (arrivals, decision 89) over P1; right = better
        imp = np.abs(np.array(ref["km_known_diff"])) - np.abs(np.array(b["km_known_diff"]))
        vs = abs(ref_pt["km_known_diff"]) - abs(d["km_known_diff"])
        lo_s, hi_s = pctl(imp)
        style.ci(axs, y + dy, vs * 100, lo_s * 100, hi_s * 100, color=col, filled=filled)
    axf.text(-0.03, y, label, ha="right", va="center", color=C["ink"], fontweight=600 if r == 0 else 400,
             transform=axf.get_yaxis_transform())
for ax, lim in ((axf, (-0.22, 0.12)), (axs, (-40, 30))):
    ax.axvline(0, color=C["ink"], lw=style.pt("stroke-hair"), zorder=1)
    ax.set_xlim(*lim); ax.set_ylim(-0.6, n - 0.4); ax.set_yticks([]); ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
axf.set_xticks([-0.2, -0.1, 0, 0.1]); axs.set_xticks([-25, 0, 25])
axf.set_xlabel("Δ Verweil-F1")
axs.set_xlabel("Δ Anteilsfehler (Pp.)")
fig.text(0.35, 0.975, "gegenüber P1; rechts = besser", ha="left", va="top", color=C["ink-2"])
fig.subplots_adjust(left=0.35, right=0.97, top=0.88, bottom=0.31)
fig.text(0.01, 0.015, "V1 (Validierung), n = 167 Aufenthalte, τ = 12 s;\ngepaarter Block-Bootstrap, 95 %-Intervall; ● ○ = Seed 0, 1",
         color=C["ink-2"], ha="left", va="bottom")
save(fig, "race_final.png")
plt.close(fig)

# ---------------------------------------------------------------- (2) the journey as one dot chart
J = json.loads((ROOT / "reports/phase4/level3/journey.json").read_text())
M = J["milestones"]; ce = J["ceilings"]
val = {m["step"]: m["value"] for m in M}
other = [m["value"] for m in M if m["kind"] in ("dead", "side")]
rows = [("Start: ByteTrack", "pt", val["ByteTrack, defaults"], "ink"),
        ("fairer Scorer", "pt", val["Fair scorer"], "ink"),
        ("Tracker-Suche", "pt", val["152 tracker settings"], "ink"),
        ("P1: + Stitching", "pt", val["Tight stitching"], "green"),
        (f"{len(other)} weitere Versuche", "many", other, "baseline"),
        ("Grenze: ideal verbunden", "range", ce["perfect_stitching"], "muted"),
        ("Grenze: Spur auf Biene", "range", ce["some_track_on_bee"], "muted")]
fig, ax = plt.subplots(figsize=style.cm(*style.BODY_CM))
n = len(rows)
for r, (lab, kind, v, col) in enumerate(rows):
    y = n - 1 - r
    if kind == "pt":
        ax.plot([v], [y], "o", ms=14, color=C[col], zorder=4)
        ax.text(v + 0.035, y, style.pct(v), va="center", ha="left", color=C["ink"], fontweight=600 if col == "green" else 400)
    elif kind == "many":
        ax.plot(v, [y] * len(v), "o", ms=10, color=C[col], mfc=C["paper"], mew=1.6, zorder=3)
        ax.text(max(v) + 0.025, y, f"{style.pct(min(v))} bis {style.pct(max(v))}", va="center", ha="left", color=C["ink-2"])
    else:
        ax.plot(v, [y, y], color=C[col], lw=style.pt("stroke-ci"), solid_capstyle="butt", zorder=3)
        ax.text(v[1] + 0.025 if v[1] < 0.85 else v[0] - 0.025, y, f"{style.pct(v[0])} bis {style.pct(v[1])}", va="center",
                ha="left" if v[1] < 0.85 else "right", color=C["ink-2"])
    ax.text(-0.02, y, lab, ha="right", va="center", color=C["ink"], fontweight=600 if col == "green" else 400,
            transform=ax.get_yaxis_transform())
ax.set_xlim(0, 1); ax.set_ylim(-0.6, n - 0.4); ax.set_yticks([]); ax.grid(axis="y", visible=False)
ax.spines["left"].set_visible(False)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0 %", "25 %", "50 %", "75 %", "100 %"])
ax.set_xlabel("ganz verfolgte Bienen (≥ 80 %)")
fig.subplots_adjust(left=0.38, right=0.94, top=0.97, bottom=0.27)
fig.text(0.01, 0.015, "V1 (Validierung), n = 167 Aufenthalte",
         color=C["ink-2"], ha="left", va="bottom")
save(fig, "journey_numberline.png")
plt.close(fig)
