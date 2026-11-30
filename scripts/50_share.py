"""Phase 6: share of lingering stays per 5-min window over a recording - the beekeeper's number (D6) - with traffic.

Run:  .venv/bin/python scripts/50_share.py --tau 12.5                       non-test 2123 runs (before the freeze)
      .venv/bin/python scripts/50_share.py --tau 12.5 --visuals             plus the slide visual
      .venv/bin/python scripts/50_share.py --final-test --visuals           after the one-time test: whole 2123 and 2125,
                                                                            tau and t0 from the freeze manifest
Input:  stays of the P1 pipeline (scripts/32_track.py + scripts/33_stays.py --bee-scale; the stays file name per recording
        comes from 33_stays.py --print-tag): before the freeze the contiguous non-test 2123 runs (seq 15-29, 35-66, 72-89);
        with --final-test the full runs data/tracks/rec2123_seq015-089/ and data/tracks/rec2125_seq000-020/ (commands
        printed if missing); data/raw/metadata.csv (start time of every sequence in its recording)
Output: reports/share/<pipeline>__tau<tau>[_final]/windows.csv, summary.md, summary.json, share_over_time.png
        (numbers only; the PNG is drawn from them, no dataset pixels); --visuals (slide style, src/tuersteher/style.py):
        reports/slides/share_windows[_final].png and km_panel[_final].png (results panel of slide 3, 10.72 x 19.05 cm),
        km_panel_top[_final].png (the same, 10.72 x 10 cm, for a second chart underneath); both panels end the time axis
        at --km-max-s (default 30 s, decision 113; ends after it are left off, never moved onto the edge)

What is computed (docs/research/research_lingering.md section 4 rule 8 = D6, decisions 15, 48, 83):
- Windows of 5 min on the recording clock (start_time_s from the dataset metadata, windows [0, 300), [300, 600), ...);
  a stay belongs to the window in which it starts (sequences are 30 s apart, so a stay's offset in its sequence is
  capped at 30 s). Minutes covered per window are reported: before the freeze the test blocks of 2123 (seq 30-34, 67-71)
  are missing, so their windows are partial (hollow markers in the figure).
- Share of lingering stays S(tau), Kaplan-Meier (durations from frames), lost = censored (decision 83):
  (a) arrivals longer than t0 (observed start, D4; t0 = 0.25 s = flicker window, the population of the tau fit) - the
      headline candidate (V1 val: predicted minus true -0.06 [-0.26, 0.15]);
  (a0) all arrivals incl. flicker-length stays (V1: -0.10);
  (b) all stays with start-censored ones as right-censored: the scorer's comparison number only, biased upward when
      most stays start in a crowd (review 23.11.), so it is listed but not drawn.
  "Arrivals" = stays with an observed start: bees that landed or walked onto the board, appeared on it, or came out of
  the hive.
- Traffic next to the share (research_lingering section 5: the share falls when foraging rises even if the number of
  lingering bees stays the same): predicted stays and arrivals per minute. Both are inflated by track fragmentation
  (V1: 477 predicted pieces for 167 clicked stays), so they show changes over time, not bee counts.
- 95 % intervals: cluster bootstrap over the sequences of the window (<= 10 clusters, so the intervals are rough); they
  cover sampling only, not the estimator error measured on V1; n stays and n arrivals are given with every share (S.40-41).
Before the freeze this uses only non-test 2123 sequences; 2125 and the test blocks need --final-test (refused without the
freeze, src/tuersteher/testgate.py; tau is applied unchanged, never refitted, decision 48).
"""
import argparse
import csv
import json
import subprocess
import sys
import warnings
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from tuersteher import survival as sv

ROOT = Path(__file__).resolve().parents[1]
FPS = 59.94
SEQ_FRAMES = 1800
P1_NAME = "y26s_l12_n40_s0__bytetrack_b1s__P1"
TRACK_CMD = "--set track_high_thresh=0.6 new_track_thresh=0.7 match_thresh=0.7 --tag P1"
STAY_ARGS = ["--relink-mode", "global", "--relink-gap-s", "1", "--relink-dist", "20", "--relink-overlap-s", "0",
             "--relink-hive", "0", "--bee-scale"]

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--km-max-s", type=int, default=30, help="with --visuals: end of the time axis of the Kaplan-Meier panels in s "
                "(default 30, decision 113); 0 = whole range, written as km_panel*_full.png")
ap.add_argument("--tau", type=float, help="lingering threshold in s (before the freeze; with --final-test the frozen tau is used)")
ap.add_argument("--t0", type=float, default=0.25, help="headline share counts arrivals longer than t0 s (default 0.25; "
                "with --final-test the frozen min stay)")
ap.add_argument("--pipeline", default=P1_NAME, help=f"tracking run name (default {P1_NAME})")
ap.add_argument("--window-s", type=float, default=300, help="window length in s, a multiple of 30 (default 300 = 5 min, D6)")
ap.add_argument("--boot", type=int, default=1000, help="cluster-bootstrap resamples (default 1000)")
ap.add_argument("--seed", type=int, default=0, help="bootstrap seed (default 0)")
ap.add_argument("--variant", default="", help="named pipeline variant after the test (decision 115: C3 = fragment rule, slit band "
                "1.5 bee lengths, front edge); its stays settings are added to the frozen ones, --tau may differ from the "
                "frozen tau, outputs get the suffix _<variant>, the clip errors come from reports/test/c3_after_test/")
ap.add_argument("--final-test", action="store_true", help="after the one-time test: whole 2123 + 2125 (decision 48)")
ap.add_argument("--visuals", action="store_true", help="also a slide visual (bee look, transparent) in reports/slides/")
a = ap.parse_args()
warnings.filterwarnings("ignore", category=RuntimeWarning)
rel = lambda p: str(p.relative_to(ROOT)) if p.resolve().is_relative_to(ROOT) else str(p)
if a.window_s % 30:
    sys.exit("Stopped: --window-s must be a multiple of 30 s (whole sequences)")
if a.final_test:
    from tuersteher import testgate
    testgate.require("50_share.py", "share per window, 2123 + 2125")
    man = json.loads(testgate.MANIFEST.read_text())
    if a.tau is not None and a.tau != man["tau"]["value"] and not a.variant:
        sys.exit(f"Stopped: --tau {a.tau:g} differs from the frozen tau {man['tau']['value']:g}")
    a.tau, a.t0 = (a.tau if a.variant and a.tau else man["tau"]["value"]), man["stays"]["min_stay_s"]
elif a.tau is None:
    sys.exit("Stopped: give --tau (before the freeze)")
VARIANTS = {"C3": ["--frag-gap-s", "1", "--frag-dist", "40", "--hive-px", "60", "--front-px", "40"]}
if a.variant:
    STAY_ARGS = STAY_ARGS + VARIANTS[a.variant]

meta = {}
with open(ROOT / "data/raw/metadata.csv", newline="", encoding="utf-8-sig") as fh:
    for r in csv.DictReader(fh):
        meta[(int(r["source_recording"]), int(r["sequence_index"]))] = float(r["start_time_s"])

blocks = json.loads((ROOT / "splits/split_v1.json").read_text())["blocks_rec2123"]
if a.final_test:
    runs = [(2123, list(range(15, 90))), (2125, list(range(0, 21)))]
else:
    non_test = sorted(set(blocks["train"]) | set(blocks["val"]) | set(blocks["buffer"]))
    runs, cur = [], [non_test[0]]
    for s in non_test[1:]:
        if s == cur[-1] + 1:
            cur.append(s)
        else:
            runs.append((2123, cur)); cur = [s]
    runs.append((2123, cur))
    for rec, seqs in runs:                                        # guard: never a test sequence before the freeze
        if rec != 2123 or set(seqs) & set(blocks["test"]):
            sys.exit("Stopped: a test sequence in a pre-freeze run")


def stays_file(d):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/33_stays.py"), "--tracks", str(d), *STAY_ARGS, "--print-tag"],
                       cwd=ROOT, capture_output=True, text=True)
    return d / r.stdout.strip() if r.returncode == 0 else None


files, missing = [], []
for rec, seqs in runs:
    d = ROOT / "data/tracks" / f"rec{rec}_seq{seqs[0]:03d}-{seqs[-1]:03d}" / a.pipeline
    f = stays_file(d) if (d / "meta.json").exists() else None
    if f is None or not f.exists():
        missing.append((rec, seqs, d)); continue
    m = json.loads((d / "meta.json").read_text())
    if m["rec"] != rec or m["seqs"] != seqs or m["frames"] != SEQ_FRAMES * len(seqs):
        sys.exit(f"Stopped: {rel(d)}/meta.json does not match rec {rec} seq {seqs[0]}-{seqs[-1]}")
    files.append((rec, seqs, f))
if missing:
    print("Stopped: stays missing. Make them with:")
    tf = " --final-test" if a.final_test else ""
    for rec, seqs, d in missing:
        sq = " ".join(map(str, seqs))
        if a.final_test:
            print(f"  .venv/bin/python scripts/31_detect_video.py --rec {rec} --seqs {sq}{tf}   (only sequences not cached yet)")
        if not (d / "tracks.csv.gz").exists():
            print(f"  .venv/bin/python scripts/32_track.py --rec {rec} --seqs {sq} {TRACK_CMD}{tf}")
        print(f"  .venv/bin/python scripts/33_stays.py --tracks {rel(d)} {' '.join(STAY_ARGS)}")
    sys.exit(1)

rows = []
for rec, seqs, f in files:
    with open(f, newline="") as fh:
        for r in csv.DictReader(fh):
            sf, ef = int(r["start_frame"]), int(r["end_frame"])
            seq = seqs[sf // SEQ_FRAMES]
            if rec == 2125 and seq == 0 and sf % SEQ_FRAMES < 600:     # camera set-up (split_v1: rec2125 seq 000 frames 0-600)
                continue
            t_rec = meta[(rec, seq)] + min((sf % SEQ_FRAMES) / FPS, 30.0 - 1e-9)
            rows.append(dict(rec=rec, seq=seq, w=int(t_rec // a.window_s), t=(ef - sf + 1) / FPS,
                             sc=r["start_censored"] == "1", ec=r["end_censored"] == "1"))

EST = {"arrivals_t0": f"(a) arrivals > {a.t0:g} s", "arrivals": "(a0) all arrivals", "all_stays": "(b) all stays (comparison only)"}


def share(sub, est):
    t = np.array([x["t"] for x in sub]); sc = np.array([x["sc"] for x in sub], bool); ec = np.array([x["ec"] for x in sub], bool)
    if not len(t):
        return float("nan")
    if est == "all_stays":
        return sv.km_at(t, ~(sc | ec), a.tau)
    m = ~sc & (t > a.t0) if est == "arrivals_t0" else ~sc
    return sv.km_at(t[m], ~ec[m], a.tau)


def boot(sub, est, rng):
    by = {}
    for x in sub:
        by.setdefault(x["seq"], []).append(x)
    G = list(by.values())
    if len(G) < 2:
        return [float("nan")] * 2
    v = []
    for _ in range(a.boot):
        pick = rng.integers(0, len(G), len(G))
        v.append(share([x for p in pick for x in G[p]], est))
    v = np.array(v); v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan")] * 2


rng = np.random.default_rng(a.seed)
seq_len_min = SEQ_FRAMES / FPS / 60
covered = {}                                                    # (rec, window) -> sequences, over all files (merge first)
for rec, seqs, _ in files:
    for s in seqs:
        covered.setdefault((rec, int(meta[(rec, s)] // a.window_s)), []).append(s)
final = []
for (rec, w), ss in sorted(covered.items()):
    ss = sorted(ss)
    sub = [x for x in rows if x["rec"] == rec and x["w"] == w]
    minutes = len(ss) * seq_len_min - (600 / FPS / 60 if rec == 2125 and 0 in ss else 0)
    n_obs = sum(1 for x in sub if not x["sc"])
    full = abs(minutes - a.window_s / 60) < 0.2
    r = dict(rec=rec, window=w, start_min=w * a.window_s / 60, end_min=(w + 1) * a.window_s / 60,
             seqs=";".join(f"{g[0]}-{g[-1]}" for g in np.split(np.array(ss), np.nonzero(np.diff(ss) > 1)[0] + 1)),
             n_seqs=len(ss), minutes_covered=round(minutes, 2), partial=not full,
             light="2125" if rec == 2125 else ("sunny" if max(ss) <= 35 else ("even" if min(ss) > 35 else "mixed")),
             n_stays=len(sub), n_arrivals=n_obs, n_arrivals_t0=sum(1 for x in sub if not x["sc"] and x["t"] > a.t0),
             n_lingering=sum(1 for x in sub if not x["sc"] and x["t"] > a.t0 and x["t"] > a.tau),   # seen longer than tau
             stays_per_min=round(len(sub) / minutes, 2), arrivals_per_min=round(n_obs / minutes, 2))
    for est in EST:
        r[f"share_{est}"] = share(sub, est)
        r[f"share_{est}_lo"], r[f"share_{est}_hi"] = boot(sub, est, rng)
    final.append(r)

OUT = ROOT / "reports/share" / f"{a.pipeline}__tau{a.tau:g}{'_final' if a.final_test else ''}{'_' + a.variant if a.variant else ''}"
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "windows.csv", "w", newline="") as fh:
    w_ = csv.DictWriter(fh, fieldnames=list(final[0])); w_.writeheader()
    w_.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in final])
tot = {}
for rec in sorted({x["rec"] for x in rows}):
    sub = [x for x in rows if x["rec"] == rec]
    tot[rec] = dict(n_stays=len(sub), n_arrivals=sum(1 for x in sub if not x["sc"]),
                    n_arrivals_t0=sum(1 for x in sub if not x["sc"] and x["t"] > a.t0),
                    n_lingering=sum(1 for x in sub if not x["sc"] and x["t"] > a.t0 and x["t"] > a.tau),
                    **{f"share_{e}": share(sub, e) for e in EST}, **{f"share_{e}_ci": boot(sub, e, rng) for e in EST})
fmt = lambda v, lo, hi: f"{v:.2f} [{lo:.2f}, {hi:.2f}]" if np.isfinite(lo) else f"{v:.2f}"
err_txt = "The estimator's own error of (a) on the hand-clicked val clip V1: -0.06 [-0.26, 0.15]."
if a.final_test:                                    # after the test: the error measured once per recording (decision 98)
    E_ = {c: json.loads((ROOT / (f"reports/test/c3_after_test/{c}__{a.variant}_tau{a.tau:g}.json" if a.variant else
                                 f"reports/test/{c}__primary.json")).read_text()) for c in ("T1", "T3")}
    err_txt = ("The estimator's own error of (a) on a hand-clicked 60-s test clip "
               + ("(decision 115, scored after the method choice): " if a.variant else "(decision 98): ")
               + "; ".join(f"{rec_} ({c}) {E_[c]['km_known_diff']:+.2f} [{E_[c]['ci95']['km_known_diff'][0]:+.2f}, "
                           f"{E_[c]['ci95']['km_known_diff'][1]:+.2f}]" for c, rec_ in (("T1", 2123), ("T3", 2125)))
               + ". A 5-min window is never compared with hand clicks directly.")
md = [f"# Share of lingering stays per {a.window_s / 60:g}-min window (tau {a.tau:g} s)", "",
      f"Generated by `scripts/50_share.py` on {datetime.now():%Y-%m-%d}; pipeline {a.pipeline}, stays files "
      f"{', '.join(f.name for _, _, f in files)}. "
      + ("Whole recordings (after the one-time test)." if a.final_test else "Non-test 2123 sequences only (before the freeze): "
         "windows with test blocks are partial."), "",
      f"Share = Kaplan-Meier S(tau), lost = censored: (a) arrivals longer than {a.t0:g} s (headline candidate), (a0) all arrivals, "
      "(b) all stays with start-censored stays as right-censored (scorer comparison only, biased upward). Arrivals = stays "
      "with an observed start (incl. bees coming out of the hive). Traffic = predicted arrivals per minute (inflated by track "
      "fragmentation: a trend, not a bee count). 95 % interval: cluster bootstrap over the window's sequences (few clusters: "
      "rough; sampling only). " + err_txt + " n lingering = arrivals > t0 seen on the board longer than tau (a stay lost "
      "before tau counts in the Kaplan-Meier share by its censoring, not in this count).", "",
      "| rec | window (min) | seqs | covered (min) | light | stays | arrivals | arrivals > t0 | n lingering | arrivals/min | "
      "share (a) | share (a0) | share (b) |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in final:
    md.append(f"| {r['rec']} | {r['start_min']:g}-{r['end_min']:g} | {r['seqs']} | {r['minutes_covered']:.1f} | {r['light']} | "
              f"{r['n_stays']} | {r['n_arrivals']} | {r['n_arrivals_t0']} | {r['n_lingering']} | {r['arrivals_per_min']:.1f} | "
              + " | ".join(fmt(r[f'share_{e}'], r[f'share_{e}_lo'], r[f'share_{e}_hi']) for e in EST) + " |")
md += ["", "Whole recording (all covered windows):", ""]
for rec, d in tot.items():
    md.append(f"- {rec}: stays {d['n_stays']}, arrivals {d['n_arrivals']}, arrivals > {a.t0:g} s {d['n_arrivals_t0']}, "
              f"n lingering {d['n_lingering']}; "
              + "; ".join(f"share {EST[e]} {fmt(d[f'share_{e}'], *d[f'share_{e}_ci'])}" for e in EST))
(OUT / "summary.md").write_text("\n".join(md) + "\n")
(OUT / "summary.json").write_text(json.dumps(dict(tau=a.tau, t0=a.t0, window_s=a.window_s, pipeline=a.pipeline,
                                                  stays_files=[rel(f) for _, _, f in files], final_test=a.final_test,
                                                  windows=final, totals=tot), indent=1, default=float))
print("\n".join(md))

# ---------------------------------------------------------------- figure: share (top) and traffic (bottom), one x axis
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tuersteher import style as st_  # noqa: E402  (design system: tokens only through style.py)
st_.use("report")
SURF, INK, INK2, MUTED = st_.C["paper"], st_.C["ink"], st_.C["ink-2"], st_.C["muted"]
LING, SENS = st_.C["linger"], st_.C["ink-2"]           # headline share (a) = lingering colour; sensitivity (a0) = ink-2
recs = sorted({r["rec"] for r in final})
fig, axes = plt.subplots(2, len(recs), figsize=(4.2 * len(recs) + 2.6, 5.6), sharex="col", squeeze=False,
                         gridspec_kw=dict(height_ratios=[3, 2]))
for c, rec in enumerate(recs):
    R = [r for r in final if r["rec"] == rec]
    x = np.array([(r["start_min"] + r["end_min"]) / 2 for r in R])
    ax = axes[0, c]
    for est, col, lab, dx in (("arrivals_t0", "linger", f"(a) arrivals > {a.t0:g} s", -0.4), ("arrivals", "ink-2", "(a0) all arrivals", 0.4)):
        for xi, r in zip(x, R):                                   # dot + square-ended 95 % interval; hollow = partial window
            if np.isfinite(r[f"share_{est}"]):
                st_.ci(ax, xi + dx, r[f"share_{est}"], r[f"share_{est}_lo"], r[f"share_{est}_hi"], col,
                       filled=not r["partial"], horizontal=False)
        ax.plot([], [], "o", color=st_.C[col], label=lab)
    ax.set_ylim(0, 1); ax.set_ylabel(f"share of stays longer than τ = {a.tau:g} s" if c == 0 else "")
    ax.set_title(f"recording {rec}" + ("  (hollow = window partly covered)" if any(r["partial"] for r in R) else ""))
    if c == 0:
        ax.legend(loc="lower left")
    ax2 = axes[1, c]
    ax2.bar(x, [r["arrivals_per_min"] for r in R], width=a.window_s / 60 * 0.8, color=MUTED, edgecolor=SURF, linewidth=2)
    for xi, r in zip(x, R):
        if r["partial"]:
            ax2.text(xi, r["arrivals_per_min"], f"{r['minutes_covered']:.1f} min", ha="center", va="bottom", color=INK2)
    ax2.set_ylabel("predicted arrivals per min\n(fragment-inflated)" if c == 0 else ""); ax2.set_xlabel("minutes into the recording")
fig.tight_layout(); fig.savefig(OUT / "share_over_time.png"); plt.close(fig)
print("wrote", rel(OUT))

if a.visuals:   # slide style "Die Türsteher" (src/tuersteher/style.py): transparent, German, drawn at slide size
    st_.use("slide")
    VIS = ROOT / "reports/slides"; VIS.mkdir(parents=True, exist_ok=True)
    sfx = ("_final" if a.final_test else "") + ("_" + a.variant if a.variant else "")
    pct_fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.0f} %")
    tau_txt = f"\u03c4 = {st_.de(a.tau, 1).replace(',0', '')} s"
    pct_ci = lambda v, lo, hi: f"{v * 100:.0f} % [{lo * 100:.0f}\u2013{hi * 100:.0f} %]"

    # 1. share of lingering arrivals per 5-min window, one panel per recording (body size); dot + 95 % interval
    #    (style.ci), hollow = window only partly covered; the whole-recording share with its interval and n as text
    fig, axs = plt.subplots(1, len(recs), figsize=st_.cm(*st_.BODY_CM), squeeze=False, sharey=True,
                            gridspec_kw=dict(width_ratios=[max(1, len({r["window"] for r in final if r["rec"] == rec}))
                                                           for rec in recs], wspace=0.08))
    for c, rec in enumerate(recs):
        ax = axs[0, c]; st_.comma(ax)
        R = [r for r in final if r["rec"] == rec]
        for r in R:
            if np.isfinite(r["share_arrivals_t0"]):
                st_.ci(ax, (r["start_min"] + r["end_min"]) / 2, r["share_arrivals_t0"], r["share_arrivals_t0_lo"],
                       r["share_arrivals_t0_hi"], "linger", filled=not r["partial"], horizontal=False)
        d = tot[rec]
        ax.text(0.03, 0.97, f"Aufnahme {rec}", transform=ax.transAxes, va="top", color=st_.INK, fontweight=600)
        lo_, hi_ = d["share_arrivals_t0_ci"]                     # whole recording: low in the panel, where no window sits
        ax.text(0.03, 0.04, f"gesamt {d['share_arrivals_t0'] * 100:.0f} %\n[{lo_ * 100:.0f}\u2013{hi_ * 100:.0f} %]\n"
                f"n = {d['n_arrivals_t0']}", transform=ax.transAxes, va="bottom", color=st_.LINGER, linespacing=1.2)
        ax.set_ylim(0, 1); ax.set_xlim(0, max(r["end_min"] for r in R)); ax.set_xlabel("Minuten \u2192")
        ax.set_xticks([m for m in range(0, int(max(r["end_min"] for r in R)) + 1, 10)])
        ax.yaxis.set_major_formatter(pct_fmt)
    axs[0, 0].set_ylabel(f"verweilt (> {tau_txt})")
    fig.subplots_adjust(left=0.15, right=0.98, top=0.97, bottom=0.30)
    fig.text(0.01, 0.015, f"Ankünfte > {st_.de(a.t0, 2)} s je 5-min-Fenster, n je Aufnahme;\n95 %-Intervall: Bootstrap über "
             "Sequenzen; hohl = Fenster nur teilweise", color=st_.INK_2, ha="left", va="bottom")
    fig.savefig(VIS / f"share_windows{sfx}.png", transparent=True); plt.close(fig)
    print("visual:", rel(VIS / f"share_windows{sfx}.png"))

    # 2. the results panel of slide 3: Kaplan-Meier step curve per recording (arrivals > t0, lost = censored),
    #    censored stays as short vertical ticks (style.km), tau as the one strong line (style.tau). Two sizes: the whole
    #    panel (10.72 x 19.05 cm, km_panel) and its top part (10.72 x 10 cm, km_panel_top) for a second chart underneath.
    #    Key under the x axis: line colour, n and censored share per recording (lost or into a crowd before the end).
    cut = a.km_max_s or None                                      # axis end (decision 113: 30 s); None = whole range
    for tag, (W_, H_), (mb, mt) in (("", st_.PANEL_CM, (4.0, 3.4)), ("_top", (st_.PANEL_CM[0], 10.0), (3.5, 1.2))):
        fig = plt.figure(figsize=st_.figsize((W_, H_)))
        ax = fig.add_axes([2.6 / W_, mb / H_, (W_ - 2.6 - 1.0) / W_, (H_ - mb - mt) / H_])
        st_.comma(ax)
        longest = max(x["t"] for x in rows if not x["sc"] and x["t"] > a.t0)
        step = next(s for s in (20, 30, 60, 120, 180, 300, 600) if longest / s <= 5)
        tmax = int(np.ceil(longest / step)) * step                # the axis ends on the first tick after the longest stay
        if cut:
            tmax, step = cut, 10 if cut <= 60 else 20
        full = "" if cut else "_full"
        merge = max(1.0, tmax / 80)                               # censor ticks merged to this spacing (they overlap anyway)
        styles, ends = {0: ("ink", "-"), 1: ("green", "-")}, []   # solid lines, told apart by colour (David 27.11.)
        for c, rec in enumerate(recs):
            sub = [x for x in rows if x["rec"] == rec and not x["sc"] and x["t"] > a.t0]
            t = np.array([x["t"] for x in sub]); ec = np.array([x["ec"] for x in sub], bool)
            K = sv.km(t, ~ec)
            shown = K["u"] <= tmax                                # ends after the axis end are left off, never moved onto it
            u = np.concatenate([[a.t0], K["u"][shown]]); S = np.concatenate([[1], K["S"][shown]])
            end = min(t.max(), tmax)
            if end > u[-1]:                                       # flat up to the last (censored) stay or the axis end
                u = np.append(u, end); S = np.append(S, S[-1])
            col, ls = styles[c % 2]
            cens = np.unique(np.minimum(np.round(t[ec & (t <= tmax)] / merge) * merge, end))   # never past the line end
            cens = cens[cens >= merge]                            # no tick before the line starts
            st_.km(ax, u, S, col, censor_t=cens, ls=ls)
            ends.append((S[-1], rec, col, len(t), ec.mean()))
            if not tag and cut:
                print(f"km panel {rec}: axis 0-{cut} s, S({cut} s) {S[-1]:.3f}, stays still followed at {cut} s: {(t >= cut).sum()} of {len(t)} "
                      f"({(t >= cut).mean() * 100:.1f} %)")
            elif not tag:
                print(f"km panel {rec}: longest stay {t.max():.1f} s, last observed end {K['u'][-1]:.1f} s (S {K['S'][-1]:.3f}, "
                      f"{int(K['n'][-1])} at risk), axis 0-{tmax} s")
        from matplotlib.lines import Line2D                       # key under the x axis: no label can touch a curve
        for k, (_, rec, col, n_, cz) in enumerate(ends):
            yk = (mb - 2.05 - 0.75 * k) / H_
            fig.add_artist(Line2D([0.6 / W_, 1.5 / W_], [yk, yk], color=st_.C[col], lw=st_.pt("stroke-hair") * 2.5))
            fig.text(1.7 / W_, yk, f"{rec}: n = {n_:,}".replace(",", ".") + f", {cz * 100:.0f} % zensiert", color=st_.C[col],
                     ha="left", va="center", fontweight=600)
        st_.tau(ax, a.tau, label=tau_txt)
        top = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
        for word, col, dx, ha in (("passiert", st_.GREEN, -4, "right"), ("verweilt", st_.LINGER, 4, "left")):
            ax.annotate(word, xy=(a.tau, 1), xycoords=top, xytext=(dx, 11), textcoords="offset points", ha=ha, va="bottom",
                        color=col, fontweight=600, annotation_clip=False)   # above the plot, one word on each side of tau
        ax.set_xlim(0, tmax); ax.set_ylim(0, 1); ax.set_xticks(range(0, tmax + 1, step))   # the last tick closes the axis (David 28.11.)
        ax.set_xlabel("Aufenthalt (s) \u2192"); ax.set_ylabel("noch auf dem Flugbrett")
        ax.yaxis.set_major_formatter(pct_fmt)
        fig.savefig(VIS / f"km_panel{tag}{sfx}{full}.png", transparent=True); plt.close(fig)
        print("visual:", rel(VIS / f"km_panel{tag}{sfx}{full}.png"))
