"""Phase 4 diagnosis: human vs. human (V1b vs. V1) and model vs. human, by how crowded a bee is, plus start/end types.

Run:  .venv/bin/python scripts/36o_human_reference.py
Input:  data/ground_truth/stays_V1_rec2123_seq063-065.csv (pass 1), stays_V1b_rec2123_seq063-065_pass2.csv (blind pass 2,
        V1 0-10 s, decision 103), the frozen P1 stays of V1 (data/tracks/V1_.../P1/stays__<P1 tag>.csv). Val only.
Output: reports/tracking/human_ceiling/human_reference.json + .md (numbers only); --visuals: reports/slides/human_vs_model.png
        (slide style, panel width: mostly tracked by how often a bee is hidden, second hand pass vs. model)

Complements the two runs of decision 103 (scripts/36_eval_stays.py -> V1b_vs_V1_0-10s.json, P1_vs_V1_0-10s.json),
without changing the frozen scorer: the matching (gate 40 px, tIoU >= 0.1, Hungarian), the click lag (15 frames), the
cut at the window end, the 0.25-s minimum for predicted stays and the verdict rule (longer than tau = lingering; censored
and shorter = undecidable) are copied from scripts/36_eval_stays.py, and its overall numbers are reproduced as a check.
What is added:
- how hidden each bee is: share of its frames with no detection of its own and another clicked bee within 40 px (the
  occlusion state of scripts/36l_failure_modes.py; a first try with "a neighbour within 40 px" alone put 119 of 127 bees
  into one group, V1 is crowded throughout); groups rarely (< 5 %), sometimes (5-25 %), often (>= 25 %) as in 36l;
- per group: mostly tracked (>= 80 % of the stay covered by the matched stay) and the verdict F1 at tau', for human vs.
  human and model vs. human on V1 0-10 s (tau' 5 s, decision 103), and for the model on V1 0-30 s (tau 12 s);
  the verdict F1 here counts GT stays of the group and their matched predictions (unmatched predictions cannot be put
  in a group, so FP from unmatched pieces are left out: slightly optimistic, stated);
- start and end types of matched pairs where both are observed inside the window (the type table of decision 103).
Intervals: bootstrap over bees, 2,000 resamples, seed 0 (optimistic for one clip).
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FPS = 59.94
GT1 = ROOT / "data/ground_truth/stays_V1_rec2123_seq063-065.csv"
GT2 = ROOT / "data/ground_truth/stays_V1b_rec2123_seq063-065_pass2.csv"
P1 = ROOT / "data/tracks/V1_rec2123_seq063-065/y26s_l12_n40_s0__bytetrack_b1s__P1/stays__f0.25_g1_d20_k2_cd40_nc0.25_h25_b15_G_o0_v0_hv0_bs.csv"
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", type=Path, default=ROOT / "reports/tracking/human_ceiling")
ap.add_argument("--pred", type=Path, default=P1, help="model stays of V1 (default: the frozen P1 file; decision 115: the C3 file)")
ap.add_argument("--tau", type=float, default=12.0, help="tau of the 0-30 s model row (default 12; decision 115: 4.4)")
ap.add_argument("--suffix", default="", help="appended to the output names (e.g. _C3)")
ap.add_argument("--visuals", action="store_true", help="also reports/slides/human_vs_model.png (slide 3, under the Kaplan-Meier panel)")
a = ap.parse_args()
LAG, GATE, MIN_TIOU = 15, 40, 0.1
GROUPS = [("rarely hidden (< 5 %)", 0, 0.05), ("sometimes (5-25 %)", 0.05, 0.25), ("often (>= 25 %)", 0.25, 1.01)]


def unlag(wps, s, e):
    fr = [w[0] for w in wps]
    play = [(k > 0 and fr[k] - fr[k - 1] == 10) or (k + 1 < len(fr) and fr[k + 1] - fr[k] == 10) for k in range(len(fr))]
    out = {}
    for w, pl in zip(wps, play):
        f = w[0] - LAG if pl else w[0]
        if s < f < e:
            out[f] = (f, w[1], w[2])
    return [out[f] for f in sorted(out)]


def pos(path, f):
    fr = [p[0] for p in path]
    return float(np.interp(f, fr, [p[1] for p in path])), float(np.interp(f, fr, [p[2] for p in path]))


def read_hand(p):
    out = []
    for r in csv.DictReader(open(p, newline="")):
        if r.get("status", "done") == "open" or "wasp" in r["flags"]:
            continue
        s, e = int(r["start_frame"]), int(r["end_frame"])
        wps = unlag(sorted(tuple(int(v) for v in w.split(":")) for w in r["waypoints"].split(";") if w), s, e)
        path = sorted([(s, float(r["start_x"]), float(r["start_y"]))] + wps + [(e, float(r["end_x"]), float(r["end_y"]))])
        out.append(dict(id=int(r["stay_id"]), s=s, e=e, path=path, ps=path[0][1:], pe=path[-1][1:], sc=r["start_censored"] != "no",
                        ec=r["end_censored"] != "no", st=r["start_type"], et=r["end_type"]))
    return out


def read_p1(p):
    out = []
    for r in csv.DictReader(open(p, newline="")):
        s, e = int(r["start_frame"]), int(r["end_frame"])
        if (e - s + 1) / FPS <= 0.25:
            continue
        path = [tuple(int(v) for v in w.split(":")) for w in r["path"].split(";") if w]
        out.append(dict(id=int(r["stay_id"]), s=s, e=e, path=path, ps=(float(r["start_x"]), float(r["start_y"])),
                        pe=(float(r["end_x"]), float(r["end_y"])), sc=r["start_censored"] == "1", ec=r["end_censored"] == "1",
                        st=r["start_type"], et=r["end_type"]))
    return out


def cut(X, hi, hand):
    out = []
    for x in X:
        if x["s"] > hi:
            continue
        if x["e"] > hi:
            x = dict(x)
            if not hand:
                x["pe"] = pos(x["path"], hi) if x["path"] else x["pe"]
            x["e"], x["ec"], x["et"] = hi, True, "window_end"
        out.append(x)
    return out


def tiou(g, p):
    i = min(g["e"], p["e"]) - max(g["s"], p["s"]) + 1
    return 0.0 if i <= 0 else i / (max(g["e"], p["e"]) - min(g["s"], p["s"]) + 1)


def gated(g, p):
    return all(np.hypot(*(np.subtract(pos(g["path"], min(max(f, g["s"]), g["e"])), pt))) <= GATE for f, pt in ((p["s"], p["ps"]), (p["e"], p["pe"])))


def match(G, P):
    from ultralytics.utils.ops import linear_sum_assignment
    T = np.zeros((len(G), len(P)))
    for i, g in enumerate(G):
        for j, p in enumerate(P):
            if p["e"] >= g["s"] and p["s"] <= g["e"] and gated(g, p):
                t = tiou(g, p)
                T[i, j] = t if t >= MIN_TIOU else 0
    r_, c_ = linear_sum_assignment(-T)
    return {i: j for i, j in zip(r_, c_) if T[i, j] > 0}


dur = lambda x: (x["e"] - x["s"] + 1) / FPS


DETS = {}
with __import__("gzip").open(ROOT / "data/detections/y26s_l12_n40_s0/rec2123_seq063.jsonl.gz", "rt") as fh:
    for line in fh:
        d = json.loads(line)
        D = np.array([[x[6], x[7], x[4]] for x in d["dets"]], np.float32).reshape(-1, 3)
        DETS[d["f"]] = D[D[:, 2] >= 0.25]


def occlusion(G):
    """Share of each stay's frames in which the bee is hidden, as in scripts/36l_failure_modes.py: no detection belongs to
    it (each detection goes to the nearest clicked bee within 20 px) while another clicked bee is within 40 px."""
    out = []
    for i, g in enumerate(G):
        n = tot = 0
        for f in range(g["s"], g["e"] + 1):           # every frame, as 36l
            act = [k for k, h in enumerate(G) if h["s"] <= f <= h["e"]]
            P = np.array([pos(G[k]["path"], f) for k in act]); me = act.index(i)
            own = False
            for x, y, _ in DETS.get(f, np.zeros((0, 3))):
                d = np.hypot(P[:, 0] - x, P[:, 1] - y); k = int(np.argmin(d))
                if k == me and d[k] <= 20:
                    own = True; break
            near = (np.hypot(P[:, 0] - P[me, 0], P[:, 1] - P[me, 1]) <= 40).sum() > 1
            n += (not own) and near; tot += 1
        out.append(n / tot if tot else 0.0)
    return np.array(out)


def per_bee(G, P, pairs, tau):
    """Coverage and verdict outcome per GT stay: 'tp', 'fn', 'fp' (matched pred lingering, GT passing), 'tn', or None."""
    cov, ver = [], []
    for i, g in enumerate(G):
        p = P[pairs[i]] if i in pairs else None
        cov.append(0.0 if p is None else max(0, min(g["e"], p["e"]) - max(g["s"], p["s"]) + 1) / (g["e"] - g["s"] + 1))
        gl = True if dur(g) > tau else (None if (g["sc"] or g["ec"]) else False)
        pl = None if p is None else dur(p) > tau
        ver.append(None if gl is None else ("tp" if gl and pl else "fn" if gl else "fp" if pl else "tn"))
    return np.array(cov), ver


def f1(ver):
    c = Counter(v for v in ver if v)
    return 2 * c["tp"] / (2 * c["tp"] + c["fp"] + c["fn"]) if c["tp"] else 0.0


def boot_ci(fun, ix, rng):
    v = [fun(rng.choice(ix, len(ix))) for _ in range(a.boot)]
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


rng = np.random.default_rng(a.seed)
res = {}
H1, H2, PP = read_hand(GT1), read_hand(GT2), read_p1(a.pred if a.pred.is_absolute() else ROOT / a.pred)
for win, hi, tau, comps in (("0-10 s", 598, 5.0, ("human", "model")), ("0-30 s", 1797, a.tau, ("model",))):
    G = cut(H1, hi, True)
    crowd = occlusion(G)
    grp = np.array([next(n for n, lo, up in GROUPS if lo <= c < up) for c in crowd])
    res[win] = dict(tau=tau, n_bees=len(G), hidden_median=float(np.median(crowd)),
                    n_by_group={n: int((grp == n).sum()) for n, _, _ in GROUPS}, comps={})
    for comp in comps:
        P = cut(H2 if comp == "human" else PP, hi, comp == "human")
        pairs = match(G, P)
        cov, ver = per_bee(G, P, pairs, tau)
        rows = {}
        for name, ix in [("all", np.arange(len(G)))] + [(n, np.nonzero(grp == n)[0]) for n, _, _ in GROUPS]:
            if not len(ix):
                continue
            rows[name] = dict(n=int(len(ix)), MT=float(np.mean(cov[ix] >= 0.8)),
                              MT_ci95=boot_ci(lambda b: np.mean(cov[b] >= 0.8), ix, rng),
                              F1=f1([ver[i] for i in ix]), F1_ci95=boot_ci(lambda b: f1([ver[i] for i in b]), ix, rng),
                              n_decidable=sum(ver[i] is not None for i in ix))
        types = {}
        if win == "0-10 s":                                  # start / end types of matched pairs, both observed in the window
            for key, obs in (("start", lambda x: not x["sc"]), ("end", lambda x: not x["ec"])):
                t = Counter()
                for i, j in pairs.items():
                    g, p = G[i], P[j]
                    if obs(g) and obs(p):
                        t[(g["st" if key == "start" else "et"], p["st" if key == "start" else "et"])] += 1
                types[key] = {f"{k[0]} -> {k[1]}": v for k, v in t.most_common()}
        res[win]["comps"][comp] = dict(n_pred=len(P), matched=len(pairs), groups=rows, types=types)

# overall disagreement between the two hand passes and crowding (is it the crowds where the person disagrees with herself?)
G = cut(H1, 598, True); crowd = occlusion(G); pairs = match(G, cut(H2, 598, True))
cov, _ = per_bee(G, cut(H2, 598, True), pairs, 5.0)
agree = cov >= 0.8
res["human_disagreement_vs_hidden"] = dict(hidden_agree_mean=float(np.mean(crowd[agree])),
                                             hidden_disagree_mean=float(np.mean(crowd[~agree])),
                                             n_agree=int(agree.sum()), n_disagree=int((~agree).sum()))
a.out.mkdir(parents=True, exist_ok=True)
(a.out / f"human_reference{a.suffix}.json").write_text(json.dumps(res, indent=1))
ci = lambda d, k: f"{d[k]:.2f} [{d[k + '_ci95'][0]:.2f}, {d[k + '_ci95'][1]:.2f}]"
md = ["# Human vs. human and model vs. human by crowding (V1, val)", "",
      "Script `scripts/36o_human_reference.py`. Hidden per bee = share of its frames with no detection of its own and another "
      "clicked bee within 40 px (as scripts/36l_failure_modes.py, groups as there). Mostly tracked = "
      "matched stay covers >= 80 %; verdict F1 at tau' (positive = longer than tau'), GT stays of the group and their "
      "matched predictions only (unmatched predicted pieces left out: slightly optimistic). Bootstrap over bees, B "
      f"{a.boot}. Reference = pass 1 (V1).", ""]
for win, R in res.items():
    if win.startswith("human"):
        continue
    md += [f"## V1 {win}, tau' {R['tau']:g} s ({R['n_bees']} bees; rarely / sometimes / often hidden: "
           + " / ".join(str(R["n_by_group"][n]) for n, _, _ in GROUPS) + " by hidden share" + ")", "",
           "| comparison | group | n | mostly tracked [95 %] | verdict F1 [95 %] (decidable) |", "|---|---|---|---|---|"]
    for comp, C in R["comps"].items():
        lab = "human vs. human (V1b vs. V1)" if comp == "human" else "model P1 vs. human (V1)"
        for g, d in C["groups"].items():
            md.append(f"| {lab} | {g} | {d['n']} | {ci(d, 'MT')} | {ci(d, 'F1')} ({d['n_decidable']}) |")
    md.append("")
    for comp, C in R["comps"].items():
        for key, t in C.get("types", {}).items():
            if t:
                md += [f"{comp}, {key} types (reference -> other), both observed in the window: "
                       + "; ".join(f"{k} {v}" for k, v in t.items()), ""]
d = res["human_disagreement_vs_hidden"]
md += [f"Where the two hand passes disagree (0-10 s; not mostly tracked by each other): {d['n_disagree']} of "
       f"{d['n_agree'] + d['n_disagree']} bees; their mean share of frames hidden {d['hidden_disagree_mean']:.2f} against "
       f"{d['hidden_agree_mean']:.2f} for the bees both passes agree on."]
(a.out / f"human_reference{a.suffix}.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

# ---------------------------------------------------------------- slide visual (--visuals): where the product works
if a.visuals:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from tuersteher import style
    style.use("slide")
    R = res["0-10 s"]["comps"]
    lab_de = {"rarely hidden (< 5 %)": "selten", "sometimes (5-25 %)": "manchmal", "often (>= 25 %)": "oft"}
    W, H = style.PANEL_CM[0], 7.6
    fig, ax = plt.subplots(figsize=style.cm(W, H))
    style.comma(ax)
    keys = [g for g, _, _ in GROUPS]
    for k, g in enumerate(keys):
        y = len(keys) - 1 - k
        h, m = R["human"]["groups"][g], R["model"]["groups"][g]
        style.ci(ax, y + 0.16, h["MT"], *h["MT_ci95"], color="ink", filled=False)
        style.ci(ax, y - 0.16, m["MT"], *m["MT_ci95"], color="green")
        ax.text(-0.03, y, f"{lab_de[g]}\nn = {m['n']}", ha="right", va="center", color=style.C["ink"],
                transform=ax.get_yaxis_transform(), linespacing=1.2)
        ax.text(1.02, y + 0.16, style.pct(h["MT"]), ha="left", va="center", color=style.C["ink"], transform=ax.get_yaxis_transform())
        ax.text(1.02, y - 0.16, style.pct(m["MT"]), ha="left", va="center", color=style.C["green"], fontweight=600,
                transform=ax.get_yaxis_transform())
    ax.set_xlim(0, 1); ax.set_ylim(-0.6, len(keys) - 0.4); ax.set_yticks([]); ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 0.5, 1.0], ["0 %", "50 %", "100 %"])
    fig.text(0.03, 0.97, "verdeckt", color=style.C["ink-2"], ha="left", va="top")
    from matplotlib.lines import Line2D                       # legend marks drawn, not typed (no glyph in IBM Plex)
    for x0, txt, col, filled in ((0.30, "Mensch", "ink", False), (0.60, "Modell", "green", True)):
        fig.add_artist(Line2D([x0 + 0.02], [0.935], marker="o", ms=11, color=style.C[col], mew=2.5,
                              mfc=style.C[col] if filled else style.C["paper"], transform=fig.transFigure))
        fig.text(x0 + 0.06, 0.97, txt, color=style.C[col], fontweight=600 if filled else 400, ha="left", va="top")
    ax.set_xlabel("ganz verfolgt (≥ 80 %) →")
    fig.subplots_adjust(left=0.27, right=0.80, top=0.84, bottom=0.20)
    p_ = ROOT / f"reports/slides/human_vs_model{a.suffix}.png"
    fig.savefig(p_, transparent=True); plt.close(fig)
    print("visual:", p_.relative_to(ROOT))
