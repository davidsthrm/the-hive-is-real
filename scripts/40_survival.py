"""Phase 5: survival analysis of predicted stays - Kaplan-Meier, two-process mixture, the threshold tau, sensitivity.

Run:  .venv/bin/python scripts/40_survival.py                         tau fit on the P1 stays of the non-test 2123 runs
      .venv/bin/python scripts/40_survival.py --boot 1000 --lrt-boot 499       more resamples (default 500 / 199)
      .venv/bin/python scripts/40_survival.py --pipeline <tracks name> --stays-tag <tag>   another pipeline (e.g. a link model)
      .venv/bin/python scripts/40_survival.py --visuals                  plus slide visuals (slide style, src/tuersteher/style.py)
      .venv/bin/python scripts/40_survival.py --final-test               after the one-time test: the FROZEN tau (manifest) on the
                                                                          whole of 2123 (seq 15-89) and 2125 (seq 0-20), no fit:
                                                                          Kaplan-Meier, median, restricted mean, share (a) per
                                                                          recording -> reports/phase5/survival/<pipeline>__final/
Input:  data/tracks/rec2123_seq<a>-<b>/<pipeline>/stays__<tag>.csv for every contiguous non-test run of splits/split_v1.json
        (2123 seq 15-29, 35-66, 72-89 = 65 sequences, 32.5 min; scripts/32_track.py + scripts/33_stays.py, commands printed
        if a run is missing); data/ground_truth/stays_V1_rec2123_seq063-065.csv (val hand stays, a check only)
Output: reports/phase5/survival/<pipeline>__<tag>/  numbers only (safe for Git): summary.json, summary.md, fits.csv,
        sensitivity.csv, share_over_tau.csv, km_<set>.csv, boot_fits.csv; figures *.png drawn from these numbers (no dataset
        pixels; PNGs under reports/ are git-ignored anyway). --visuals (slide style "Die Türsteher", German, transparent,
        drawn at slide size): reports/phase5/visuals/km_tau.png (survival curve with tau, 16 x 9 cm), km_panel.png (the same
        at panel size 10.72 x 19.05 cm) and tau_why.png (probability that a stay of t s belongs to the lingering process: 50 % exactly at tau)
        Test blocks and rec 2125 are never read: tau is fitted before the freeze and applied unchanged (decision 48).

What is computed (docs/research/research_lingering.md sections 3-4, decisions 10-15, 48, 83; maths in src/tuersteher/survival.py):
- Stays: every predicted stay of the runs; duration from its frames, (end - start + 1) / 59.94 s (the CSV's duration_s is
  rounded to 3 decimals); its sequence = the sequence of its start frame; light subgroup by sequence (2123 sunny =
  seq <= 35, even after, as scripts/15_make_split.py).
- D4: stays with an unknown start (clip_start, from_crowd, image_border) are left out of the fit and the Kaplan-Meier
  curve (KM needs the start of each stay). Counted. The rest are called arrivals here: landed or walked onto the board,
  appeared on it, or came out of the hive.
- D5: a `lost` end is censored (primary, decision 83) or ended (sensitivity). Crowd ends, image border and run ends are
  censored; left_board and entered_hive are observed ends.
- t0: stays no longer than t0 cannot be told from detector flicker (primary 0.25 s = the flicker window of the stay
  extraction; hand-clicked stays are never that short, V1 minimum 0.68 s). They are left out of the fit (left
  truncation) and, for the same population, of the headline share; 0 and 0.5 s as sensitivity.
- Fits: mixtures of k = 1, 2, 3 exponentials by maximum likelihood with censoring (following Langton et al. 1995, extended
  to censored stays); AIC, BIC; one vs. two processes by a parametric-bootstrap likelihood-ratio test (after McLachlan 1987).
- tau = t_c of the two-process fit (Sibly et al. 1990; criterion of Slater & Lester 1982): the duration that minimises
  misassigned stays. 95 % interval by a cluster bootstrap over sequences (stays of one sequence share light and crowding);
  the interval is conditional on k = 2, t0 and D5, so it is shown with the sensitivity range (t0, D5, k = 3: criterion
  between the slowest component and all faster ones, light subgroups). Fits whose slow mean runs beyond 10 x the longest
  stay are not identified and count as "no two processes" in the bootstrap.
- Share of lingering stays S(tau) over a tau grid, Kaplan-Meier with the cluster-bootstrap interval:
  (a) arrivals longer than t0 - the headline candidate (same population as the tau fit; V1 error -0.06 [-0.26, 0.15]);
  (a0) all arrivals (incl. stays <= t0; V1 error -0.10); (a-ended) (a) with lost = ended (D5 sensitivity);
  (b) all stays with start-censored ones counted as right-censored = the scorer's comparison number only: with ~2/3 of
  the predicted stays starting in a crowd it is biased upward (review 23.11.: truth 0.26 -> 0.62 in a simulation), so it
  is never the beekeeper's share. Restricted mean dwell time up to L = 30 s, KM median.
- Check on V1 (val, hand stays): the same fits on the hand-clicked stays with an observed start. V1 is a judgment sample
  (crowded, lingering over-represented, decision 21), so it checks the shape, not the population tau.

Why this way: tau has no ground truth (the evaluation plan says so); the registered rule (D2 c, decision 11) estimates it
from the dwell times themselves, and the share is reported over a tau range so no conclusion hangs on one value (S.40-42).
"""
import argparse
import csv
import json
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
P1_TAG = "f0.25_g1_d20_k2_cd40_nc0.25_h25_b15_G_o0_v0_hv0_bs"
P1_STAYS_CMD = ("--relink-mode global --relink-gap-s 1 --relink-dist 20 --relink-overlap-s 0 --relink-hive 0 --bee-scale")

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--pipeline", default=P1_NAME, help=f"tracking run name under data/tracks/<run>/ (default {P1_NAME})")
ap.add_argument("--stays-tag", default=P1_TAG, help=f"stays file tag (default P1: {P1_TAG})")
ap.add_argument("--t0", type=float, default=0.25, help="stays <= t0 s are left out of the fit and the headline share (default 0.25)")
ap.add_argument("--t0s", type=float, nargs="*", default=[0.0, 0.25, 0.5], help="t0 values for the sensitivity table")
ap.add_argument("--taus", type=float, nargs="*", default=[1, 2, 3, 5, 7.5, 10, 12.5, 15, 20, 30, 45, 60],
                help="tau grid for the share sensitivity (s)")
ap.add_argument("--L", type=float, default=30.0, help="restricted mean dwell time up to L s (default 30)")
ap.add_argument("--boot", type=int, default=500, help="cluster-bootstrap resamples over sequences (default 500)")
ap.add_argument("--lrt-boot", type=int, default=199, help="parametric-bootstrap resamples of the 1-vs-2 test (default 199)")
ap.add_argument("--seed", type=int, default=0, help="bootstrap seed (default 0)")
ap.add_argument("--no-v1", action="store_true", help="skip the V1 hand-stay check")
ap.add_argument("--visuals", action="store_true", help="also draw slide visuals into reports/phase5/visuals/")
ap.add_argument("--out", type=Path, default=ROOT / "reports/phase5/survival", help="output root (default reports/phase5/survival)")
ap.add_argument("--final-test", action="store_true", help="after the one-time test: apply the FROZEN tau (no fit) to the "
                "whole of 2123 and 2125: Kaplan-Meier, median, restricted mean, share per recording (testgate)")
a = ap.parse_args()
warnings.filterwarnings("ignore", category=RuntimeWarning)
rel = lambda p: str(p.relative_to(ROOT)) if p.resolve().is_relative_to(ROOT) else str(p)
nan = float("nan")


def q95(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [nan, nan]

# ---------------------------------------------------------------- --final-test: the FROZEN tau on whole recordings (no fit)
if a.final_test:
    import subprocess
    from tuersteher import testgate
    testgate.require("40_survival.py", "frozen tau on whole 2123 + 2125 (no refit)")
    man = json.loads(testgate.MANIFEST.read_text())
    TAU, T0 = man["tau"]["value"], man["stays"]["min_stay_s"]
    STAY_ARGS = man["stays"]["args"] + ["--bee-scale"]
    RUNS = [(2123, list(range(15, 90))), (2125, list(range(0, 21)))]
    OUT = a.out / f"{a.pipeline}__final"; OUT.mkdir(parents=True, exist_ok=True)
    clip_err = {}                                             # the estimator's measured error on the test clips (numbers only)
    for c_, rec_ in (("T1", 2123), ("T3", 2125)):
        p_ = ROOT / f"reports/phase4/test/{c_}__primary.json"
        if p_.exists():
            r_ = json.loads(p_.read_text())
            clip_err[rec_] = dict(clip=c_, diff=r_["km_known_diff"], ci95=r_["ci95"]["km_known_diff"])
    res, curves = dict(date=datetime.now().isoformat(timespec="seconds"), script="scripts/40_survival.py --final-test",
                       pipeline=a.pipeline, tau=TAU, t0=T0, L=a.L, boot=a.boot, seed=a.seed, frozen_from=rel(testgate.MANIFEST),
                       note="tau applied unchanged (decision 48); no fit on these data", recordings={}), {}
    for rec, seqs in RUNS:
        d = ROOT / "data/tracks" / f"rec{rec}_seq{seqs[0]:03d}-{seqs[-1]:03d}" / a.pipeline
        r = subprocess.run([sys.executable, str(ROOT / "scripts/33_stays.py"), "--tracks", str(d), *STAY_ARGS, "--print-tag"],
                           cwd=ROOT, capture_output=True, text=True)
        f = d / r.stdout.strip()
        if r.returncode or not f.exists():
            sys.exit(f"Stopped: stays of rec {rec} seq {seqs[0]}-{seqs[-1]} missing ({rel(f)}); run 32_track.py --final-test "
                     f"and 33_stays.py {' '.join(STAY_ARGS)} first")
        m = json.loads((d / "meta.json").read_text())
        if m["rec"] != rec or m["seqs"] != seqs or m["frames"] != SEQ_FRAMES * len(seqs):
            sys.exit(f"Stopped: {rel(d)}/meta.json does not match rec {rec} seq {seqs[0]}-{seqs[-1]}")
        S_ = []
        with open(f, newline="") as fh:
            for x in csv.DictReader(fh):
                sf, ef = int(x["start_frame"]), int(x["end_frame"])
                if rec == 2125 and sf < 600:                      # camera set-up (split_v1: rec2125 seq 000 frames 0-600)
                    continue
                S_.append((((ef - sf + 1) / FPS), x["start_censored"] == "1", x["end_censored"] == "1",
                           x["end_type"] == "lost", seqs[sf // SEQ_FRAMES]))
        t = np.array([s[0] for s in S_]); sc = np.array([s[1] for s in S_]); ec = np.array([s[2] for s in S_])
        lost = np.array([s[3] for s in S_]); sq = np.array([s[4] for s in S_])
        sets = {"a": (~sc & (t > T0), ~ec), "a0": (~sc, ~ec), "a_ended": (~sc & (t > T0), ~ec | lost)}

        def stats(ix):
            out = {}
            for k_, (msk, ev) in sets.items():
                j = ix[msk[ix]]
                out[f"share_{k_}"] = sv.km_at(t[j], ev[j], TAU)
            j = ix[sets["a"][0][ix]]; ev = sets["a"][1][j]
            out.update(median_s=sv.km_quantile(t[j], ev, 0.5), rmst_L=sv.rmst(t[j], ev, a.L))
            return out

        allix = np.arange(len(t))
        point = stats(allix)
        groups = [np.nonzero(sq == s)[0] for s in sorted(set(sq))]
        rng = np.random.default_rng(a.seed)
        B = [stats(np.concatenate([groups[p] for p in rng.integers(0, len(groups), len(groups))])) for _ in range(a.boot)]
        msk, ev = sets["a"]
        res["recordings"][str(rec)] = dict(
            seqs=[seqs[0], seqs[-1]], n_sequences=len(groups), minutes=round(len(seqs) * SEQ_FRAMES / FPS / 60 - (600 / FPS / 60 if rec == 2125 else 0), 2),
            stays_file=rel(f), n_stays=len(t), n_arrivals=int((~sc).sum()), n_arrivals_t0=int(msk.sum()),
            n_ends_observed=int(ev[msk].sum()), n_lingering=int((msk & (t > TAU)).sum()),
            **{k_: v_ for k_, v_ in point.items()}, **{f"{k_}_ci95": q95([b[k_] for b in B]) for k_ in point},
            test_clip_error=clip_err.get(rec))
        K = sv.km(t[msk], ev[msk]); lo, hi = sv.km_band(K)
        curves[rec] = (K, lo, hi, t[msk & ~ev])
        with open(OUT / f"km_{rec}.csv", "w", newline="") as fh:
            w_ = csv.writer(fh); w_.writerow(["t_s", "S", "lo95", "hi95", "at_risk", "ends"])
            w_.writerows([[round(u, 4), round(s, 5), round(l_, 5), round(h_, 5), int(n_), int(d_)]
                          for u, s, l_, h_, n_, d_ in zip(K["u"], K["S"], lo, hi, K["n"], K["d"])])
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    ci = lambda R, k, p=2: f"{R[k]:.{p}f} [{R[k + '_ci95'][0]:.{p}f}, {R[k + '_ci95'][1]:.{p}f}]"
    md = [f"# Frozen tau on whole recordings (tau {TAU:g} s, arrivals > {T0:g} s, no refit)", "",
          f"Generated by `scripts/40_survival.py --final-test` on {res['date'][:10]}; pipeline {a.pipeline}; tau and t0 from "
          f"`{rel(testgate.MANIFEST)}` (decision 48: applied unchanged). Kaplan-Meier on arrivals (observed start, D4) longer than "
          f"t0, lost = censored (decision 83); 95 % intervals: cluster bootstrap over sequences, B {a.boot}, seed {a.seed}; they "
          "cover sampling only. The estimator's own error, measured once on a hand-clicked 60-s test clip per recording, is "
          "listed next to it (decision 98). n lingering = arrivals seen longer than tau (stays lost before tau enter the share "
          "through censoring, not this count). With few observed ends the median rests on few events: its interval can "
          "touch the estimate.", "",
          "| recording | minutes | stays | arrivals > t0 (observed ends) | n lingering | **share (a) S(tau)** | (a0) all arrivals | (a) lost = ended | "
          f"median dwell (s) | restricted mean to {a.L:g} s (s) | test-clip error of (a) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for rec, R in res["recordings"].items():
        ce = R["test_clip_error"]
        md.append(f"| {rec} | {R['minutes']:.1f} | {R['n_stays']} | {R['n_arrivals_t0']} ({R['n_ends_observed']}) | {R['n_lingering']} | **{ci(R, 'share_a')}** | "
                  f"{ci(R, 'share_a0')} | {ci(R, 'share_a_ended')} | {ci(R, 'median_s', 1)} | {ci(R, 'rmst_L', 1)} | "
                  + (f"{ce['clip']} {ce['diff']:+.2f} [{ce['ci95'][0]:+.2f}, {ce['ci95'][1]:+.2f}]" if ce else "-") + " |")
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tuersteher import style
    style.use("report")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for k_, (rec, (K, lo, hi, cens)) in enumerate(curves.items()):
        col, ls = ("ink", "-") if k_ == 0 else ("ink-2", (0, (6, 3)))
        u = np.concatenate([[T0], K["u"]]); S = np.concatenate([[1], K["S"]])
        L_ = np.concatenate([[1], lo]); H_ = np.concatenate([[1], hi])
        tl = max(cens.max() if len(cens) else 0, u[-1])
        if tl > u[-1]:                                            # flat until the last (censored) stay, as Kaplan-Meier is drawn
            u, S, L_, H_ = np.append(u, min(tl, 120)), np.append(S, S[-1]), np.append(L_, L_[-1]), np.append(H_, H_[-1])
        keep = u <= 120
        ax.fill_between(u[keep], L_[keep], H_[keep], step="post", color=style.C["rule"], lw=0)
        R = res["recordings"][str(rec)]
        style.km(ax, u[keep], S[keep], col, label=f"{rec}: share > tau {R['share_a']:.2f} (n {R['n_arrivals_t0']})",
                 censor_t=np.unique(np.round(cens[cens <= 120])), ls=ls)
    style.tau(ax, TAU, label=f"tau {TAU:g} s")
    ax.set_xlim(0, 120); ax.set_xlabel("stay on the board (s)"); ax.set_ylabel("share still on the board, S(t)")
    ax.set_title("Kaplan-Meier of arrivals > t0, whole recordings (lost = censored; band = 95 % log-log)")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "km_final.png"); plt.close(fig)
    print(f"wrote {rel(OUT)}")
    sys.exit(0)

# ---------------------------------------------------------------- runs (contiguous non-test 2123 sequences)
blocks = json.loads((ROOT / "splits/split_v1.json").read_text())["blocks_rec2123"]
non_test = sorted(set(blocks["train"]) | set(blocks["val"]) | set(blocks["buffer"]))
if set(non_test) & set(blocks["test"]):
    sys.exit("Stopped: split blocks overlap with the test blocks")
runs, cur = [], [non_test[0]]
for s in non_test[1:]:
    if s == cur[-1] + 1:
        cur.append(s)
    else:
        runs.append(cur); cur = [s]
runs.append(cur)
missing, files = [], []
for r in runs:
    d = ROOT / "data/tracks" / f"rec2123_seq{r[0]:03d}-{r[-1]:03d}" / a.pipeline
    f = d / f"stays__{a.stays_tag}.csv"
    if not f.exists():
        missing.append((r, d, f))
        continue
    m = json.loads((d / "meta.json").read_text())                     # the folder must hold exactly this run
    if m["rec"] != 2123 or m["seqs"] != r or m["frames"] != SEQ_FRAMES * len(r):
        sys.exit(f"Stopped: {rel(d)}/meta.json does not match rec 2123 seq {r[0]}-{r[-1]} ({m['rec']}, {m['seqs'][:3]}...)")
    files.append((r, f))
if missing:
    print("Stopped: stays missing for these runs. Make them with:")
    for r, d, f in missing:
        if not (d / "tracks.csv.gz").exists():
            print(f"  .venv/bin/python scripts/32_track.py --rec 2123 --seqs {' '.join(map(str, r))} "
                  "--set track_high_thresh=0.6 new_track_thresh=0.7 match_thresh=0.7 --tag P1")
        print(f"  .venv/bin/python scripts/33_stays.py --tracks {rel(d)} {P1_STAYS_CMD}")
    sys.exit(1)


# ---------------------------------------------------------------- read stays
def read_pred(path, run):
    out = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            sf, ef = int(r["start_frame"]), int(r["end_frame"])
            out.append(dict(t=(ef - sf + 1) / FPS, sc=r["start_censored"] == "1", ec=r["end_censored"] == "1",
                            lost=r["end_type"] == "lost", seq=run[sf // SEQ_FRAMES], start=r["start_type"], end=r["end_type"]))
    return out


stays = [x for r, f in files for x in read_pred(f, r)]
T = np.array([x["t"] for x in stays]); SC = np.array([x["sc"] for x in stays]); EC = np.array([x["ec"] for x in stays])
LOST = np.array([x["lost"] for x in stays]); SEQ = np.array([x["seq"] for x in stays])
SUNNY = SEQ <= 35
stays_json = json.loads(files[0][1].with_suffix(".json").read_text())
stays_settings = {k: v for k, v in stays_json.get("settings", {}).items() if k not in ("tracks",)}


def events(d5):
    """Observed end flags under D5 (lost = censored or ended)."""
    return ~EC | (LOST if d5 == "ended" else np.zeros_like(LOST))


def tau_fit(mask, d5, t0, k=2, seed=0, starts=8):
    f = sv.fit_expmix(T[mask], events(d5)[mask], k, t0, starts=starts, seed=seed)
    return f, (sv.bout_criterion(f) if f else dict(tc=nan, fast_above=nan, slow_below=nan, degenerate=True))


def cluster_boot(fun, mask, B, seed):
    """Resample sequences with replacement (stays travel with their sequence), apply fun(index array)."""
    rng = np.random.default_rng(seed)
    idx = np.nonzero(mask)[0]
    groups = {}
    for i in idx:
        groups.setdefault(SEQ[i], []).append(i)
    G = [np.array(groups[k_]) for k_ in sorted(groups)]
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(G), len(G))
        out.append(fun(np.concatenate([G[p] for p in pick])))
    return np.array(out, float)


OBS = ~SC                                                     # D4: arrivals (observed start)
OBS_T0 = OBS & (T > a.t0)                                     # ... longer than t0 (same population as the fit)
res = dict(date=datetime.now().isoformat(timespec="seconds"), script="scripts/40_survival.py", pipeline=a.pipeline,
           stays_tag=a.stays_tag, stays_settings=stays_settings, runs=[[r[0], r[-1]] for r in runs],
           n_sequences=len(non_test), minutes=round(len(non_test) * SEQ_FRAMES / FPS / 60, 1), n_stays=len(stays),
           n_arrivals=int(OBS.sum()), n_arrivals_le_t0=int((OBS & (T <= a.t0)).sum()),
           n_arrivals_single_frame=int((OBS & (T <= 1.5 / FPS)).sum()),
           start_types={k: int(sum(1 for x in stays if x["start"] == k)) for k in sorted({x["start"] for x in stays})},
           end_types={k: int(sum(1 for x in stays if x["end"] == k)) for k in sorted({x["end"] for x in stays})},
           t0=a.t0, boot=a.boot, lrt_boot=a.lrt_boot, seed=a.seed)
print(f"{len(stays)} predicted stays in {len(runs)} runs ({res['minutes']} min); arrivals (observed start) {OBS.sum()}, of "
      f"them <= t0 {res['n_arrivals_le_t0']} (single frame {res['n_arrivals_single_frame']}); left out by D4: {(~OBS).sum()}")

# ---------------------------------------------------------------- fits: k = 1, 2, 3 x t0 x D5
fit_rows = []


def fit_row(set_, d5, t0, k, f, bc):
    return dict(set=set_, d5=d5, t0=t0, k=k, n=f["n"], events=f["events"], ll=round(f["ll"], 2), aic=round(f["aic"], 2),
                bic=round(f["bic"], 2), grad=f["grad_norm"], converged=f["converged"],
                weights=";".join(f"{w:.4f}" for w in f["w"]), means_s=";".join(f"{m:.3f}" for m in f["mean_s"]),
                tc=round(bc["tc"], 3) if k > 1 else "", degenerate=bc.get("degenerate", "") if k > 1 else "")


for d5 in ("censored", "ended"):
    for t0 in sorted(set(a.t0s) | {a.t0}):
        for k in (1, 2, 3):
            f, bc = tau_fit(OBS, d5, t0, k)
            if f is not None:
                fit_rows.append(fit_row("all", d5, t0, k, f, bc))
for name, m in (("sunny", OBS & SUNNY), ("even", OBS & ~SUNNY)):
    for d5 in ("censored", "ended"):
        f, bc = tau_fit(m, d5, a.t0, 2)
        if f is not None:
            fit_rows.append(fit_row(name, d5, a.t0, 2, f, bc))

# primary fit + bootstrap interval of tau
f2, bc2 = tau_fit(OBS, "censored", a.t0, 2)
f1, _ = tau_fit(OBS, "censored", a.t0, 1)
f3, bc3 = tau_fit(OBS, "censored", a.t0, 3)
if f2 is None or bc2["degenerate"]:
    sys.exit("Stopped: the primary two-process fit is degenerate or failed; no tau (report the one-process result)")
print(f"two-process fit (t0 {a.t0} s, lost = censored): weights {np.round(f2['w'], 3)}, means {np.round(f2['mean_s'], 2)} s, "
      f"t_c {bc2['tc']:.2f} s; misassigned: fast above {bc2['fast_above']:.3f}, slow below {bc2['slow_below']:.3f}; "
      f"converged {f2['converged']} (gradient {f2['grad_norm']:.1e})")
lrt = sv.lrt_one_vs_two(T[OBS], events("censored")[OBS], a.t0, B=a.lrt_boot, seed=a.seed)
print(f"one vs. two processes: LR {lrt['lr']:.1f}, parametric-bootstrap p {lrt['p']:.3f} (B {lrt['B']}); "
      f"BIC k1 {f1['bic']:.1f}, k2 {f2['bic']:.1f}, k3 {f3['bic']:.1f}")


boot_fits = []                                                # every resample's fit, for the uncertainty in the visuals


def boot_tc(ix):
    f = sv.fit_expmix(T[ix], events("censored")[ix], 2, a.t0, starts=3)
    tc = sv.bout_criterion(f)["tc"] if f else nan
    if f:
        boot_fits.append(dict(w_fast=f["w"][0], mean_fast_s=f["mean_s"][0], w_slow=f["w"][1], mean_slow_s=f["mean_s"][1], tc=tc))
    return tc


def p_lingering(fit, t):
    """Probability that a stay that ends after t s comes from the slow (lingering) process: w_s f_s(t) / sum_k w_k f_k(t).
    It is 0.5 exactly at the bout criterion t_c (there both weighted densities are equal)."""
    t = np.asarray(t, float)
    dens = fit["w"][None, :] * fit["lam"][None, :] * np.exp(-np.outer(t, fit["lam"]))
    return dens[:, -1] / dens.sum(1)


tb = cluster_boot(boot_tc, OBS, a.boot, a.seed)
tau_ci = q95(tb)
print(f"tau = t_c {bc2['tc']:.2f} s, 95 % cluster-bootstrap interval [{tau_ci[0]:.2f}, {tau_ci[1]:.2f}] "
      f"({np.isfinite(tb).sum()} of {a.boot} resamples with two distinct, identified processes)")

# sensitivity of tau (point estimates; interval for the primary only)
sens = []
for d5 in ("censored", "ended"):
    for t0 in sorted(set(a.t0s) | {a.t0}):
        for k in (2, 3):
            f, bc = tau_fit(OBS, d5, t0, k)
            sens.append(dict(what=f"D5 {d5}, t0 {t0:g} s, k {k}", d5=d5, t0=t0, k=k, set="all", tau=bc["tc"]))
    for name, m in (("sunny", OBS & SUNNY), ("even", OBS & ~SUNNY)):
        f, bc = tau_fit(m, d5, a.t0, 2)
        sens.append(dict(what=f"D5 {d5}, light {name}, t0 {a.t0:g} s, k 2", d5=d5, t0=a.t0, k=2, set=name, tau=bc["tc"]))
sens_tau = [s["tau"] for s in sens if np.isfinite(s["tau"])]

# ---------------------------------------------------------------- share of lingering stays over tau
EV_ALL = ~(SC | EC)                     # (b) all stays: start- or end-censored = right-censored (scorer's km_surv)
ALL = np.ones(len(T), bool)
EST = {"arrivals_t0": (OBS_T0, events("censored"), "(a) arrivals > t0, lost = censored (headline candidate)"),
       "arrivals": (OBS, events("censored"), "(a0) all arrivals incl. <= t0"),
       "arrivals_t0_lost_ended": (OBS_T0, events("ended"), "(a) with lost = ended (D5 sensitivity)"),
       "all_stays": (ALL, EV_ALL, "(b) all stays, start-censored as right-censored: scorer comparison only, biased upward")}


def km_at_set(est, tau, ix=None):
    mask, ev, _ = EST[est]
    if ix is None:
        return sv.km_at(T[mask], ev[mask], tau)
    ix = ix[mask[ix]]
    return sv.km_at(T[ix], ev[ix], tau)


share_rows = []
for tau in a.taus:
    row = dict(tau=tau)
    for est, (mask, _, _) in EST.items():
        row[est] = km_at_set(est, tau)
        row[est + "_lo"], row[est + "_hi"] = q95(cluster_boot(lambda ix: km_at_set(est, tau, ix), ALL, min(a.boot, 300), a.seed + 1))
    share_rows.append(row)
share_tau = {}
for est in ("arrivals_t0", "arrivals", "all_stays"):
    share_tau[est] = (km_at_set(est, bc2["tc"]), q95(cluster_boot(lambda ix: km_at_set(est, bc2["tc"], ix), ALL, a.boot, a.seed + 2)))
    print(f"share of lingering stays at tau {bc2['tc']:.2f} s, {EST[est][2]}: {share_tau[est][0]:.3f} "
          f"[{share_tau[est][1][0]:.3f}, {share_tau[est][1][1]:.3f}]")

# KM summaries per subgroup (arrivals > t0, lost = censored)
km_sets = {"all": OBS_T0, "sunny": OBS_T0 & SUNNY, "even": OBS_T0 & ~SUNNY, "all incl. <= t0": OBS}
km_sum = {}
for name, m in km_sets.items():
    ev = events("censored")[m]
    K = sv.km(T[m], ev); lo, hi = sv.km_band(K)
    km_sum[name] = dict(n=int(m.sum()), events=int(ev.sum()), median_s=sv.km_quantile(T[m], ev, 0.5),
                        p90_s=sv.km_quantile(T[m], ev, 0.9), rmst_L=sv.rmst(T[m], ev, a.L), S_L=sv.km_at(T[m], ev, a.L),
                        L_within_data=bool(T[m].max() >= a.L), curve=(K, lo, hi))

# ---------------------------------------------------------------- V1 hand stays (val): shape check
v1 = None
gt_path = ROOT / "data/ground_truth/stays_V1_rec2123_seq063-065.csv"
if not a.no_v1 and gt_path.exists():
    rows = [r for r in csv.DictReader(open(gt_path, newline="")) if r.get("status", "done") != "open" and "wasp" not in r["flags"]]
    gt_t = np.array([(int(r["end_frame"]) - int(r["start_frame"]) + 1) / FPS for r in rows])
    gt_sc = np.array([r["start_censored"] != "no" for r in rows]); gt_ec = np.array([r["end_censored"] != "no" for r in rows])
    o = ~gt_sc
    g1 = sv.fit_expmix(gt_t[o], ~gt_ec[o], 1, a.t0)
    glrt = sv.lrt_one_vs_two(gt_t[o], ~gt_ec[o], a.t0, B=a.lrt_boot, seed=a.seed)
    g2 = glrt["fit2"]
    v1 = dict(n=int(o.sum()), events=int((~gt_ec[o]).sum()), n_all=len(rows), min_duration_s=float(gt_t.min()),
              mean_one_process_s=float(g1["mean_s"][0]) if g1 else nan,
              two_process=dict(weights=g2["w"].tolist(), means_s=g2["mean_s"].tolist(), tc=sv.bout_criterion(g2)["tc"]) if g2 else None,
              lrt=dict(lr=glrt["lr"], p=glrt["p"], B=glrt["B"]),
              share_at_tau=sv.km_at(gt_t[o], ~gt_ec[o], bc2["tc"]), median_s=sv.km_quantile(gt_t[o], ~gt_ec[o], 0.5))
    Kv = sv.km(gt_t[o], ~gt_ec[o]); v1["curve"] = (Kv, *sv.km_band(Kv))
    print(f"V1 hand stays (val) with an observed start: n {v1['n']}, events {v1['events']}; one process mean "
          f"{v1['mean_one_process_s']:.1f} s; 1-vs-2 LR {glrt['lr']:.2f}, p {glrt['p']:.2f}; share at tau {v1['share_at_tau']:.2f}")

# ---------------------------------------------------------------- write numbers
OUT = (a.out if a.out.is_absolute() else ROOT / a.out) / f"{a.pipeline}__{a.stays_tag}"
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "fits.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(fit_rows[0])); w.writeheader(); w.writerows(fit_rows)
with open(OUT / "boot_fits.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["w_fast", "mean_fast_s", "w_slow", "mean_slow_s", "tc"]); w.writeheader(); w.writerows(boot_fits)
with open(OUT / "sensitivity.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(sens[0])); w.writeheader(); w.writerows(sens)
with open(OUT / "share_over_tau.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(share_rows[0])); w.writeheader(); w.writerows(share_rows)
for name, d in km_sum.items():
    K, lo, hi = d["curve"]
    with open(OUT / f"km_{name.replace(' ', '_').replace('<=', 'le').replace('.', '')}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["t_s", "S", "lo95", "hi95", "at_risk", "events"])
        w.writerows([[round(u, 4), round(s, 5), round(l_, 5), round(h_, 5), int(n_), int(d_)]
                     for u, s, l_, h_, n_, d_ in zip(K["u"], K["S"], lo, hi, K["n"], K["d"])])
tau_round = round(bc2["tc"] * 2) / 2
res.update(
    tau=dict(tc=bc2["tc"], ci95=tau_ci, boot_valid=int(np.isfinite(tb).sum()), rounded_0_5=tau_round,
             misassigned_fast_above=bc2["fast_above"], misassigned_slow_below=bc2["slow_below"],
             share_bias_from_misassignment=bc2["fast_above"] - bc2["slow_below"],
             sensitivity_range=[float(min(sens_tau)), float(max(sens_tau))] if sens_tau else [nan, nan]),
    two_process=dict(weights=f2["w"].tolist(), means_s=f2["mean_s"].tolist(), ll=f2["ll"], bic=f2["bic"], n=f2["n"],
                     events=f2["events"], grad_norm=f2["grad_norm"], converged=f2["converged"]),
    one_process=dict(mean_s=float(f1["mean_s"][0]), bic=f1["bic"]),
    three_process=dict(weights=f3["w"].tolist(), means_s=f3["mean_s"].tolist(), bic=f3["bic"], tc_slowest_vs_rest=bc3["tc"]),
    lrt_one_vs_two=dict(lr=lrt["lr"], p=lrt["p"], B=lrt["B"]),
    share_at_tau={k: dict(value=v, ci95=ci, estimator=EST[k][2]) for k, (v, ci) in share_tau.items()},
    km={k: {kk: vv for kk, vv in d.items() if kk != "curve"} for k, d in km_sum.items()},
    v1_check=None if v1 is None else {k: v for k, v in v1.items() if k != "curve"})
(OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))

ci = lambda v: f"[{v[0]:.2f}, {v[1]:.2f}]"
p90txt = lambda v: "not reached" if np.isnan(v) else f"{v:.2f}"
md = [f"# Survival analysis of predicted stays: {a.pipeline} / {a.stays_tag}", "",
      f"Generated by `scripts/40_survival.py` on {res['date'][:10]}. Non-test 2123 runs {', '.join(f'{r[0]}-{r[-1]}' for r in runs)} "
      f"({res['n_sequences']} sequences, {res['minutes']} min). Numbers only; rules in the script docstring.", "",
      "## Stays", "",
      f"- predicted stays {len(stays)}; arrivals (observed start, D4) **{OBS.sum()}**, of them <= t0 = {a.t0:g} s: "
      f"{res['n_arrivals_le_t0']} (single frame {res['n_arrivals_single_frame']}); left out by D4 {(~OBS).sum()} "
      f"(start types: {', '.join(f'{k} {v}' for k, v in res['start_types'].items())})",
      f"- end types: {', '.join(f'{k} {v}' for k, v in res['end_types'].items())}",
      f"- fit set: arrivals longer than t0: n {f2['n']}, observed ends {f2['events']} (lost = censored)", "",
      "## tau (two-process model)", "",
      f"- fast process (passing): weight {f2['w'][0]:.3f}, mean {f2['mean_s'][0]:.2f} s; slow process (lingering): weight "
      f"{f2['w'][1]:.3f}, mean {f2['mean_s'][1]:.1f} s (converged: {f2['converged']})",
      f"- **tau = t_c = {bc2['tc']:.2f} s**, 95 % cluster-bootstrap interval over sequences {ci(tau_ci)} "
      f"({res['tau']['boot_valid']} of {a.boot} resamples with two distinct, identified processes); rounded {tau_round:g} s. "
      f"The interval is conditional on k = 2, t0 = {a.t0:g} s and lost = censored; across the sensitivity settings below tau "
      f"ranges {res['tau']['sensitivity_range'][0]:.1f}-{res['tau']['sensitivity_range'][1]:.1f} s.",
      f"- expected misassigned at t_c: {bc2['fast_above']:.1%} of all stays are fast stays longer than tau, "
      f"{bc2['slow_below']:.1%} slow stays shorter; the criterion minimises their sum, so the share above tau is biased by "
      f"{bc2['fast_above'] - bc2['slow_below']:+.1%} against the slow process' weight",
      f"- one vs. two processes: LR {lrt['lr']:.1f}, parametric-bootstrap p {lrt['p']:.3f} (B {lrt['B']}; the smallest possible "
      f"p is {1 / (lrt['B'] + 1):.3f}); BIC k=1 {f1['bic']:.1f}, k=2 {f2['bic']:.1f}, k=3 {f3['bic']:.1f} (lower = better)",
      f"- three processes: weights {', '.join(f'{w:.3f}' for w in f3['w'])}, means {', '.join(f'{m:.2f}' for m in f3['mean_s'])} s; "
      f"criterion slowest vs. all faster {bc3['tc']:.2f} s", "",
      "| sensitivity | tau (s) |", "|---|---|"] + [f"| {s['what']} | {s['tau']:.2f} |" for s in sens] + ["",
      "## Share of lingering stays S(tau), Kaplan-Meier, 95 % cluster bootstrap over sequences", "",
      "| tau (s) | " + " | ".join(EST[e][2] for e in EST) + " |", "|---|" + "---|" * len(EST)] + \
     [f"| {r['tau']:g} | " + " | ".join(f"{r[e]:.3f} {ci([r[e + '_lo'], r[e + '_hi']])}" for e in EST) + " |" for r in share_rows] + ["",
      f"At tau = {bc2['tc']:.2f} s: " + "; ".join(f"{EST[k][2]} {v:.3f} {ci(c)}" for k, (v, c) in share_tau.items()) + ".", "",
      "## Dwell times (Kaplan-Meier, arrivals > t0 unless noted, lost = censored)", "",
      "| set | n | ends | median (s) | p90 (s) | restricted mean to L (s) | S(L) |", "|---|---|---|---|---|---|---|"] + \
     [f"| {k} | {d['n']} | {d['events']} | {d['median_s']:.2f} | {p90txt(d['p90_s'])} | {d['rmst_L']:.2f} | {d['S_L']:.3f} |"
      for k, d in km_sum.items()] + ["", f"L = {a.L:g} s. p90 'not reached': the curve stays above 10 % (heavy censoring)."]
if v1:
    tp = v1["two_process"]
    md += ["", "## Check: V1 hand stays (val, judgment sample)", "",
           f"- observed start n {v1['n']} (of {v1['n_all']}), observed ends {v1['events']}; shortest hand stay {v1['min_duration_s']:.2f} s; "
           f"one process: mean {v1['mean_one_process_s']:.1f} s",
           f"- one vs. two processes: LR {v1['lrt']['lr']:.2f}, p {v1['lrt']['p']:.2f}; two-process criterion "
           f"{(tp['tc'] if tp else nan):.2f} s (nan = the two components collapse into one)",
           f"- KM median {v1['median_s']:.1f} s; share longer than tau {v1['share_at_tau']:.2f}"]
(OUT / "summary.md").write_text("\n".join(md) + "\n")
print("wrote", rel(OUT))

# ---------------------------------------------------------------- figures (analysis style of scripts/25_figures.py)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tuersteher import style as _sty  # noqa: E402  (design system: tokens only through style.py)
_sty.use("report")
INK, INK2, MUTED = _sty.C["ink"], _sty.C["ink-2"], _sty.C["muted"]
MODEL, HAND, PASS_C, LING_C = _sty.C["green"], _sty.C["ink"], _sty.C["pass"], _sty.C["linger"]   # colour roles
tau = bc2["tc"]


def step(ax, K, lo, hi, col, label, tmax, t_from=0.0):
    u = np.concatenate([[t_from], K["u"]]); S = np.concatenate([[1], K["S"]])
    l_ = np.concatenate([[1], lo]); h_ = np.concatenate([[1], hi])
    keep = u <= tmax
    ax.fill_between(u[keep], l_[keep], h_[keep], step="post", color=col, alpha=0.15, lw=0)
    ax.step(u[keep], S[keep], where="post", color=col, lw=2, label=label)


# 1. log-survivor plot with the two-process fit (arrivals > t0: the fitted population)
fig, ax = plt.subplots(figsize=(7.2, 4.4))
tmax = 120
K, lo, hi = km_sum["all"]["curve"]
step(ax, K, lo, hi, MODEL, f"predicted arrivals > {a.t0:g} s (n {km_sum['all']['n']})", tmax, a.t0)
tt = np.linspace(a.t0, tmax, 400)
ax.plot(tt, sv.mix_surv_trunc(f2, tt), color=INK2, lw=1.5, ls="--",
        label=f"two-process fit (means {f2['mean_s'][0]:.1f} s / {f2['mean_s'][1]:.0f} s)")
s0 = sv.mix_surv(f2, [a.t0])[0]                     # the two components on the same truncated scale: two straight lines
for kk, (col, nm_) in enumerate(((PASS_C, "passing component"), (LING_C, "lingering component"))):
    ax.plot(tt, f2["w"][kk] * np.exp(-f2["lam"][kk] * tt) / s0, color=col, lw=1, ls=":", label=nm_)
if v1:
    Kv, lov, hiv = v1["curve"]
    step(ax, Kv, lov, hiv, HAND, f"V1 hand stays, observed start (val, n {v1['n']})", tmax)
ax.axvspan(*tau_ci, color=_sty.C["rule"], lw=0)
ax.axvline(tau, color=INK, lw=1)
ax.text(tau, 0.012, f"  τ = {tau:.1f} s", color=INK, va="bottom")
ax.set_yscale("log"); ax.set_ylim(0.01, 1.05); ax.set_xlim(0, tmax)
ax.set_xlabel("time on the landing board (s)"); ax.set_ylabel("share of stays still on the board (log)")
ax.legend(loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "km_logsurvivor.png"); plt.close(fig)

# 2. share over tau (arrival estimators only; the all-stays number is a biased comparison value, not drawn)
fig, ax = plt.subplots(figsize=(7.2, 4.0))
tg = np.array([r["tau"] for r in share_rows])
for est, col, ls, lab in (("arrivals_t0", MODEL, "-", f"arrivals > {a.t0:g} s (same population as the τ fit)"),
                          ("arrivals", INK2, "--", "all arrivals, incl. flicker-length stays")):
    v = np.array([r[est] for r in share_rows]); l_ = np.array([r[est + "_lo"] for r in share_rows]); h_ = np.array([r[est + "_hi"] for r in share_rows])
    ax.fill_between(tg, l_, h_, color=col, alpha=0.15, lw=0)
    ax.plot(tg, v, ls, marker="o", color=col, lw=2, ms=5, label=lab)
ax.axvspan(*tau_ci, color=_sty.C["rule"], lw=0); ax.axvline(tau, color=INK, lw=1)
ax.text(tau, 0.02, f"  τ = {tau:.1f} s", color=INK)
ax.set_xscale("log"); ax.set_xticks(tg); ax.set_xticklabels([f"{x:g}" for x in tg])
ax.set_ylim(0, 1); ax.set_xlabel("threshold τ (s)"); ax.set_ylabel("share of lingering stays S(τ)")
ax.legend()
fig.tight_layout(); fig.savefig(OUT / "share_over_tau.png"); plt.close(fig)
print("figures:", rel(OUT / "km_logsurvivor.png"), rel(OUT / "share_over_tau.png"))

if a.visuals:   # slide style "Die Türsteher" (src/tuersteher/style.py): transparent, German, drawn at slide size
    from tuersteher import style as st_
    st_.use("slide")
    VIS = ROOT / "reports/phase5/visuals"; VIS.mkdir(parents=True, exist_ok=True)
    pct_fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.0f} %")
    tau_txt = f"\u03c4 = {st_.de(tau_round, 1).replace(',0', '')} s"
    K, lo, hi = km_sum["all"]["curve"]
    u = np.concatenate([[a.t0], K["u"]]); S = np.concatenate([[1], K["S"]]); keep = u <= 75
    s_tau = share_tau["arrivals_t0"][0]
    # km_tau.png = body size (landscape), km_panel.png = the full-height panel (10.72 x 19.05 cm, 9:16)
    for name, size in (("km_tau.png", (16.0, 9.0)), ("km_panel.png", st_.PANEL_CM)):
        fig, ax = plt.subplots(figsize=st_.figsize(size))
        ax.fill_between(u[keep & (u <= tau)], 0, S[keep & (u <= tau)], step="post", color=st_.PASS, lw=0)
        ax.fill_between(u[keep & (u >= tau)], 0, S[keep & (u >= tau)], step="post", color=st_.LINGER, lw=0)
        ax.step(u[keep], S[keep], where="post", color=st_.INK, lw=1.5)
        ax.axvline(tau, color=st_.INK, lw=st_.TAU_PT)
        ax.text(tau + 1.5, 0.95, tau_txt, color=st_.INK, fontweight=600, va="top")
        ax.text(tau + 1.5, min(s_tau + 0.06, 0.85), f"verweilen: {st_.pct(s_tau)}", color=st_.LINGER, fontweight=600)
        ax.text(1, 0.04 + S[keep & (u <= tau)].min(), "passiert", color=st_.GREEN, fontweight=600, rotation=90, va="bottom")
        ax.set_xlim(0, 75); ax.set_ylim(0, 1.02)
        ax.set_xlabel("Aufenthalt (s) \u2192"); ax.set_ylabel("noch auf dem Flugbrett")
        ax.yaxis.set_major_formatter(pct_fmt)
        fig.tight_layout(); fig.savefig(VIS / name); plt.close(fig)
        print("visual:", rel(VIS / name))

    # why tau: probability that a stay of t s belongs to the lingering process; 50 % exactly at tau
    fig, ax = plt.subplots(figsize=st_.figsize((16.0, 9.0)))
    tg = np.geomspace(max(a.t0, 0.3), 120, 400)
    for bf in boot_fits[:200]:
        if np.isfinite(bf["tc"]):
            fb = dict(w=np.array([bf["w_fast"], bf["w_slow"]]), lam=1 / np.array([bf["mean_fast_s"], bf["mean_slow_s"]]))
            ax.plot(tg, p_lingering(fb, tg), color=st_.RULE, lw=0.6, zorder=1)
    pl = p_lingering(f2, tg)
    ax.fill_between(tg, 0, pl, color=st_.LINGER, lw=0, zorder=2)
    ax.fill_between(tg, pl, 1, color=st_.PASS, lw=0, zorder=2)
    ax.plot(tg, pl, color=st_.INK, lw=2, zorder=4)
    ax.axhline(0.5, color=st_.PAPER, lw=1, ls=":", zorder=3)
    ax.axvline(tau, color=st_.INK, lw=st_.TAU_PT, zorder=3)
    ax.scatter([tau], [0.5], s=220, marker="h", c=st_.PAPER, edgecolors=st_.INK, linewidths=1.6, zorder=5)
    ax.text(tau * 1.12, 0.44, tau_txt, color=st_.PAPER, fontweight=600, va="top", zorder=6)
    ax.text(tau * 1.12, 0.32, f"95-%-Intervall {tau_ci[0]:.0f}\u2013{tau_ci[1]:.0f} s", color=st_.PAPER, va="top", zorder=6)
    ax.text(0.45, 0.86, "passiert", color=st_.PAPER, fontweight=600)
    ax.text(45, 0.08, "verweilt", color=st_.PAPER, fontweight=600, ha="center")
    sx = [x["tau"] for x in sens if np.isfinite(x["tau"]) and x["t0"] >= a.t0]          # strip above the plot
    ax.scatter(sx, np.full(len(sx), 1.07), s=60, marker="h", c=st_.RULE, edgecolors=st_.INK_2, linewidths=0.6, clip_on=False, zorder=5)
    ax.scatter([tau], [1.07], s=80, marker="h", c=st_.LINGER, edgecolors=st_.INK, linewidths=0.8, clip_on=False, zorder=6)
    ax.set_xscale("log"); ax.set_xlim(tg[0], 120); ax.set_ylim(0, 1)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100]); ax.set_xticklabels(["0,5", "1", "2", "5", "10", "20", "50", "100"])
    ax.set_xlabel("Aufenthalt beim Abflug (s) \u2192"); ax.set_ylabel("gehört zu den Verweilern")
    ax.yaxis.set_major_formatter(pct_fmt)
    fig.tight_layout(); fig.savefig(VIS / "tau_why.png", bbox_inches="tight"); plt.close(fig)
    print("visual:", rel(VIS / "tau_why.png"))
