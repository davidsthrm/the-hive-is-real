"""Share of long stays without tracking (B3) and honest bounds for the tracked share (B4), decision 108.

Run:  .venv/bin/python scripts/55_share_from_counts.py              non-test 2123 runs + V1 (val); no test data
Out:  reports/share/counts_estimator/summary.md, summary.json, acf.csv   numbers only

B3, how it works (M/G/inf queue; Goldenshluger 2016, arXiv 1508.00076; Bingham & Pitts 1999): if bees arrive at random
and each stays an independent time with survival S(t), the number on the board N(t) has autocovariance
    cov(N(t), N(t+h)) = lambda * integral_h^inf S(u) du,
so the autocorrelation (without detector noise) is the stationary-excess survival R(h) = (1/mu) integral_h^inf S.
For the two-process model S(u) = sum p_i exp(-u/m_i): R(h) = sum w_i exp(-h/m_i), w_i = p_i m_i / mu. Fitting two
exponentials to the count autocovariance (lags >= 0.5 s, so detector flicker and the lag-0 noise nugget stay out) gives
w_i, m_i, then p_i proportional to w_i / m_i and the share S(12) = sum p_i exp(-12/m_i). It uses only per-frame counts
(median count error ~1 bee), no identities, no slit rule. Assumptions: stationary arrivals, stays independent of
crowding, counts unbiased; trends in traffic add slow covariance (named in the summary).
Check (decision 108 rule): the fitted R(h) must lie inside the 95 % band of R measured by hand: Kaplan-Meier of the
remaining stay of bees present at a moment (TR01-TR03 window starts, 255 bees, h = 5, 10 s; V1 bees at clip start,
followed up to 90 s, h = 10, 30 s).

B4 (Peterson 1976, PNAS 73:11-13): the share of arrivals > 0.25 s staying longer than tau = 12 s, with every censored
end once counted as an exit at its last sighting (lower bound) and once as staying beyond tau (upper bound); uncertain
"went into the hive" ends are treated as censored for the upper bound. Reported on the non-test 2123 runs and on V1,
where the hand truth (0.63) shows whether the band covers it.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--stride", type=int, default=3, help="use every n-th frame for the counts (default 3 = 20 Hz)")
ap.add_argument("--max-lag-s", type=float, default=240.0)
ap.add_argument("--min-lag-s", type=float, default=0.5)
ap.add_argument("--tau", type=float, default=12.0)
a = ap.parse_args()

from matplotlib.path import Path as MPath  # noqa: E402
from tuersteher import survival as SV  # noqa: E402

FPS, SEQ = 59.94005994005994, 1800
man = json.loads((ROOT / "reports/test/freeze/freeze_manifest.json").read_text())
CONF = man["detector"]["operating_conf"]
POLY = MPath(np.array(json.loads((ROOT / "config/roi.json").read_text())["recordings"]["2123"]["polygon"], float))
DET = ROOT / "data/detections/y26s_l12_n40_s0"
RUNS = [range(15, 30), range(35, 67), range(72, 90)]           # the non-test 2123 runs of the tau fit (decision 88)
OUT = ROOT / "reports/share/counts_estimator"; OUT.mkdir(parents=True, exist_ok=True)
dt = a.stride / FPS


# ---------- counts ----------
def counts(seqs):
    out = []
    for s in seqs:
        with gzip.open(DET / f"rec2123_seq{s:03d}.jsonl.gz", "rt") as fh:
            for i, line in enumerate(fh):
                if i % a.stride:
                    continue
                d = json.loads(line)
                c = np.array([[x[6], x[7]] for x in d["dets"] if x[4] >= CONF]).reshape(-1, 2)
                out.append(int(POLY.contains_points(c).sum()) if len(c) else 0)
    return np.array(out, float)


series = [counts(r) for r in RUNS]
L = int(round(a.max_lag_s / dt))


def acov(x, L):
    x = x - x.mean(); n = len(x)
    return np.array([np.dot(x[:n - k], x[k:]) / (n - k) for k in range(L + 1)])


cov = [acov(x, L) for x in series]
w_run = np.array([len(x) for x in series], float)
C = np.average(np.vstack(cov), axis=0, weights=w_run)
lags = np.arange(L + 1) * dt


def fit2(lags, C, lo):
    """Two exponentials A1 e^(-h/m1) + A2 e^(-h/m2) on lags >= lo, by grid over (m1, m2) and least squares for A >= 0."""
    k = lags >= lo; h, y = lags[k], C[k]
    best = None
    for m1 in np.geomspace(0.3, 30, 60):
        for m2 in np.geomspace(10, 2000, 70):
            if m2 <= m1 * 1.5:
                continue
            X = np.stack([np.exp(-h / m1), np.exp(-h / m2)], 1)
            A, *_ = np.linalg.lstsq(X, y, rcond=None)
            if (A < 0).any():
                continue
            sse = float(((X @ A - y) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, m1, m2, A)
    sse, m1, m2, A = best
    w = A / A.sum()
    p = (w / np.array([m1, m2])); p = p / p.sum()
    S_tau = float(p[0] * np.exp(-a.tau / m1) + p[1] * np.exp(-a.tau / m2))
    R = lambda hh: float(w[0] * np.exp(-hh / m1) + w[1] * np.exp(-hh / m2))  # noqa: E731
    return dict(m_fast=float(m1), m_slow=float(m2), w_fast=float(w[0]), w_slow=float(w[1]), p_fast=float(p[0]), p_slow=float(p[1]),
                share_tau=S_tau, nugget=float(C[0] - A.sum()), R5=R(5), R10=R(10), R30=R(30), mean_count=float(np.mean(np.concatenate(series))))


pooled = fit2(lags, C, a.min_lag_s)
per_run = [fit2(lags, acov(x, L), a.min_lag_s) for x in series]
pd.DataFrame({"lag_s": lags, "acov_pooled": C}).to_csv(OUT / "acf.csv", index=False)


# ---------- hand-measured remaining stay of bees present at a moment ----------
def residual(csv, until_s=None):
    g = pd.read_csv(csv); g = g[(g.status == "done") & (g.start_frame == 0)]
    t = g.duration_s.values.astype(float)
    ev = (g.end_censored.astype(str) == "no").values
    if until_s is not None:                                  # V1 clip window is 90 s
        ev = ev & (t <= until_s); t = np.minimum(t, until_s)
    return t, ev


def km_ci(t, ev, x, B=2000, seed=0):
    rng = np.random.default_rng(seed); est = SV.km_at(t, ev, x)
    bs = [SV.km_at(t[i], ev[i], x) for i in (rng.integers(0, len(t), len(t)) for _ in range(B))]
    return est, [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]


tr = [residual(ROOT / f"data/ground_truth/stays_TR0{k}_rec2123_seq{s:03d}-{s:03d}.csv") for k, s in ((1, 16), (2, 38), (3, 56))]
tr_t = np.concatenate([x[0] for x in tr]); tr_e = np.concatenate([x[1] for x in tr])
v1_t, v1_e = residual(ROOT / "data/ground_truth/stays_V1_rec2123_seq063-065.csv", 90.0)
hand = {"TR R(5)": km_ci(tr_t, tr_e, 5), "TR R(10)": km_ci(tr_t, tr_e, 10), "V1 R(10)": km_ci(v1_t, v1_e, 10), "V1 R(30)": km_ci(v1_t, v1_e, 30)}
model = {"TR R(5)": pooled["R5"], "TR R(10)": pooled["R10"], "V1 R(10)": pooled["R10"], "V1 R(30)": pooled["R30"]}
inside = {k: hand[k][1][0] <= model[k] <= hand[k][1][1] for k in hand}
adopt = all(inside.values())


# ---------- B4: Peterson bounds on the tracked share ----------
def arrivals(csv, until_frame=None):
    p = pd.read_csv(csv)
    if until_frame is not None:
        p = p[p.start_frame < until_frame]
    p = p[(p.start_censored == 0) & (p.duration_s > 0.25)]
    return p


def bounds(p):
    t = p.duration_s.values.astype(float); cen = p.end_censored.values.astype(bool)
    hive = (p.end_type == "entered_hive").values
    point = SV.km_at(t, ~cen, a.tau)
    lower = float(np.mean(t > a.tau))                        # every censored stay ends at its last sighting
    unc = cen | hive                                         # uncertain = censored or typed "into the hive"
    upper = float(np.mean((t > a.tau) | unc))                # every uncertain stay outlives tau
    return dict(n=int(len(t)), point=point, lower=lower, upper=upper, share_censored=float(cen.mean()), share_hive_ends=float(hive.mean()))


nt = pd.concat([arrivals(ROOT / f"data/tracks/rec2123_seq{r[0]:03d}-{r[-1]:03d}/y26s_l12_n40_s0__bytetrack_b1s__P1/stays__f0.25_g1_d20_k2_cd40_nc0.25_h25_b15_G_o0_v0_hv0_bs.csv") for r in RUNS])
b_nt = bounds(nt)
b_v1 = bounds(arrivals(ROOT / "data/tracks/V1_rec2123_seq063-065/y26s_l12_n40_s0__bytetrack_b1s__P1/stays__f0.25_g1_d20_k2_cd40_nc0.25_h25_b15_G_o0_v0_hv0_bs.csv", 1798))

res = dict(rule="decision 108", B3=dict(pooled=pooled, per_run=per_run, hand=hand, model=model, inside=inside, adopted=adopt,
                                        stride=a.stride, min_lag_s=a.min_lag_s, max_lag_s=a.max_lag_s),
           B4=dict(non_test_2123=b_nt, V1=b_v1, V1_true=0.629))
(OUT / "summary.json").write_text(json.dumps(res, indent=1))
f = lambda v: f"{v:.2f}"  # noqa: E731
md = ["# Share without tracking (B3) and Peterson bounds (B4) – decision 108", "",
      f"`scripts/55_share_from_counts.py`; non-test 2123 runs ({sum(len(r) for r in RUNS)} sequences, {sum(len(x) for x in series) * dt / 60:.1f} min) and V1 (val). "
      f"Counts: detector v1, confidence ≥ {CONF:.3f}, centroid in ROI v1, every {a.stride}rd frame; autocovariance fitted on lags {a.min_lag_s:g}–{a.max_lag_s:g} s.", "",
      "## B3: share from the count autocorrelation (M/G/∞)", "",
      "| | fast mean (s) | slow mean (s) | weight in counts fast / slow | share of arrivals fast / slow | **S(12)** |", "|---|---|---|---|---|---|",
      f"| pooled | {pooled['m_fast']:.1f} | {pooled['m_slow']:.0f} | {f(pooled['w_fast'])} / {f(pooled['w_slow'])} | {f(pooled['p_fast'])} / {f(pooled['p_slow'])} | **{f(pooled['share_tau'])}** |"]
for k, r in enumerate(per_run):
    md.append(f"| run {RUNS[k][0]}–{RUNS[k][-1]} | {r['m_fast']:.1f} | {r['m_slow']:.0f} | {f(r['w_fast'])} / {f(r['w_slow'])} | {f(r['p_fast'])} / {f(r['p_slow'])} | {f(r['share_tau'])} |")
md += ["", "Check against the remaining stay measured by hand (bees present at a moment, Kaplan–Meier, 95 % bootstrap):", "",
       "| quantity | by hand [95 %] | from the counts | inside |", "|---|---|---|---|"]
for k in hand:
    md.append(f"| {k} | {f(hand[k][0])} [{f(hand[k][1][0])}, {f(hand[k][1][1])}] | {f(model[k])} | {'yes' if inside[k] else 'no'} |")
md += ["", f"**Rule of decision 108: {'adopted as a second, tracking-free estimator' if adopt else 'not adopted'}.**", "",
       "For comparison: tracked two-process fit (decision 88) fast 3.2 s / slow 98 s, weights 0.55 / 0.45, share of arrivals > 12 s 0.42; hand truth on the clips V1 0.63, T1 0.70 (2123).", "",
       "## B4: Peterson bounds on the tracked share (arrivals > 0.25 s, τ 12 s)", "",
       "| data | arrivals | Kaplan–Meier (headline) | lower bound (censored = left) | upper bound (censored or 'into the hive' = stayed) | censored | 'into the hive' ends |", "|---|---|---|---|---|---|---|",
       f"| non-test 2123 | {b_nt['n']} | {f(b_nt['point'])} | {f(b_nt['lower'])} | {f(b_nt['upper'])} | {f(b_nt['share_censored'])} | {f(b_nt['share_hive_ends'])} |",
       f"| V1 (val), hand truth 0.63 | {b_v1['n']} | {f(b_v1['point'])} | {f(b_v1['lower'])} | {f(b_v1['upper'])} | {f(b_v1['share_censored'])} | {f(b_v1['share_hive_ends'])} |",
       "", "Limits: B3 assumes stationary, random arrivals and stays that do not depend on crowding; traffic trends add slow covariance. B4's band is wide by construction: it says how much the share could move if every uncertain end were the opposite of what the pipeline assumes."]
(OUT / "summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
