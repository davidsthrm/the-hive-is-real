"""Survival analysis of stays (Phase 5): Kaplan-Meier, restricted mean, censored exponential mixtures, bout criterion.

Used by scripts/40_survival.py (tau fit, Kaplan-Meier, sensitivity) and scripts/50_share.py (share per window).
numpy only (no scipy in .venv): the mixture is fitted by EM and polished by Newton steps on the exact gradient.

Background (docs/research/research_lingering.md sections 3-4):
- Kaplan & Meier (1958): S(t) = prod over event times u <= t of (1 - d_u / n_u); right-censored stays leave the risk set
  without an event. Greenwood variance, confidence band on the log(-log S) scale (stays inside [0, 1]).
- Two-process model (Sibly, Nott & Fletcher 1990, Anim Behav 39:63-69): stays of a fast process (passing) and a slow
  process (lingering) give a mixture of two exponentials, S(t) = p exp(-lf t) + (1 - p) exp(-ls t). Fitted by maximum
  likelihood on the stays themselves, following Langton, Collett & Sibly (1995, Behaviour 132:781-799), extended here to
  right-censored stays (they contribute S(t) instead of f(t)). Left truncation at t0 (stays shorter than t0 are dropped,
  e.g. tracker flicker) is exact for an exponential mixture: each component is memoryless, so fitting x = t - t0 gives
  the same rates and weights p'_k ~ p_k exp(-l_k t0); the weights are mapped back (checked exactly, review 23.11.).
- Bout criterion (Slater & Lester 1982, Behaviour 79:153-161, via Sibly et al. 1990): t_c = ln(Nf lf / (Ns ls)) / (lf - ls)
  minimises the expected number of misassigned stays (fast stays longer than t_c + slow stays shorter than t_c). It
  weights both errors equally, so the share above t_c is biased by (fast above) - (slow below); both are reported.
  With k >= 3 components the same minimisation is solved numerically for the split {fast ones} | {slowest}.
- Identification: if the slow component's mean runs far beyond the longest observed stay (> 10 x), the data only say
  "some stays never end before censoring", the rate is not identified and t_c would depend on an arbitrary boundary
  value; such fits are flagged (criterion = nan, degenerate). Newton steps are damped (Levenberg-Marquardt shift of the
  Hessian) so the polish does not stall near a boundary; the gradient norm is returned as a convergence check.
- One vs. two processes: the likelihood-ratio statistic of nested mixtures has no chi-square null distribution
  (regularity conditions fail), so its p value comes from a parametric bootstrap after McLachlan (1987, Applied
  Statistics 36:318-324; there for normal mixtures), here for censored exponential mixtures: simulate stays from the
  fitted one-process model with censoring drawn from the reverse Kaplan-Meier of the censoring times (resampling
  censored data: Efron 1981, JASA 76:312-319), refit both models with the same effort as the observed fits.
"""
import numpy as np


# ---------------------------------------------------------------- Kaplan-Meier
def km(t, ev):
    """Kaplan-Meier estimate. t: durations, ev: True = observed end (event), False = right-censored.
    Returns dict with event times u, S(u) just after u, number at risk n, events d, Greenwood variance var."""
    t = np.asarray(t, float); ev = np.asarray(ev, bool)
    u, d = np.unique(t[ev], return_counts=True)
    n = (len(t) - np.searchsorted(np.sort(t), u, side="left")).astype(float)   # at risk = stays with t >= u
    d = d.astype(float)
    S = np.cumprod(1 - d / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.cumsum(np.where(n > d, d / (n * (n - d)), np.inf))
    var = np.where(np.isfinite(g), S ** 2 * np.where(np.isfinite(g), g, 0.0), np.nan)
    return dict(u=u, S=S, n=n, d=d, var=var)


def km_at(t, ev, x):
    """S(x) = estimated share of stays lasting longer than x (nan without data or without any observed end: then the
    curve is not estimable, not 1). Beyond the longest stay the last value is held (Kaplan & Meier: undefined there if
    the longest stay is censored), so callers check x against the data where it matters."""
    if len(t) == 0 or not np.any(ev):
        return float("nan")
    K = km(t, ev)
    i = np.searchsorted(K["u"], x, side="right") - 1
    return 1.0 if i < 0 else float(K["S"][i])


def km_band(K, z=1.959964):
    """Pointwise 95 % interval for S on the log(-log S) scale (Kalbfleisch & Prentice, The Statistical Analysis of
    Failure Time Data, Wiley 1980), as arrays lo, hi. Where S reaches 0 the band is returned as [0, 1]."""
    S = K["S"]
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt(K["var"]) / (S * np.abs(np.log(S)))
        lo, hi = S ** np.exp(z * se), S ** np.exp(-z * se)
    lo = np.where(np.isfinite(lo), lo, 0.0); hi = np.where(np.isfinite(hi), hi, 1.0)
    return np.clip(lo, 0, 1), np.clip(hi, 0, 1)


def km_quantile(t, ev, q):
    """Smallest event time u with S(u) <= 1 - q (q = 0.5: median dwell time); nan if the curve never gets there."""
    K = km(t, ev)
    i = np.nonzero(K["S"] <= 1 - q + 1e-12)[0]
    return float(K["u"][i[0]]) if len(i) else float("nan")


def rmst(t, ev, L):
    """Restricted mean dwell time up to L = area under S(t) on [0, L] (Kaplan & Meier 1958 section 2.3; Royston & Parmar 2013)."""
    K = km(t, ev)
    u = K["u"][K["u"] < L]; S = K["S"][: len(u)]
    edges = np.concatenate([[0.0], u, [L]])
    heights = np.concatenate([[1.0], S])
    return float((np.diff(edges) * heights).sum())


# ---------------------------------------------------------------- exponential mixtures with censoring
def _resp(x, d, w, lam):
    """log of w_k g_k(x_i) per stay and component; g = lam exp(-lam x) for events, exp(-lam x) for censored stays."""
    return np.log(w)[None, :] + d[:, None] * np.log(lam)[None, :] - x[:, None] * lam[None, :]


def _ll_r(x, d, w, lam):
    L = _resp(x, d, w, lam)
    m = L.max(1, keepdims=True)
    s = np.exp(L - m)
    tot = s.sum(1, keepdims=True)
    return float((m[:, 0] + np.log(tot[:, 0])).sum()), s / tot


def _unpack(th, k):
    eta = np.concatenate([[0.0], th[: k - 1]])
    w = np.exp(eta - eta.max()); w /= w.sum()
    return w, np.exp(th[k - 1:])


def _grad(x, d, th, k):
    w, lam = _unpack(th, k)
    ll, r = _ll_r(x, d, w, lam)
    g_eta = (r - w[None, :]).sum(0)[1:]                                    # softmax weights, component 0 fixed
    g_lam = (r * (d[:, None] - lam[None, :] * x[:, None])).sum(0)          # d ll / d log lam_k
    return ll, np.concatenate([g_eta, g_lam])


def fit_expmix(t, ev, k=2, t0=0.0, starts=8, seed=0, em_iter=1000, newton_iter=200):
    """Maximum-likelihood mixture of k exponentials for right-censored durations, left-truncated at t0.

    t, ev: durations (s) and event flags; stays with t <= t0 are dropped. Returns dict with weights w (on the
    original, untruncated scale) and rates lam (1/s), sorted from fast to slow, the log-likelihood ll, the number of
    stays n and events, AIC, BIC, the gradient norm at the optimum and `converged` (gradient norm < 1e-6 n), and t_max
    (longest stay in the fit set, for the identification check). Several EM starts (spread rates), best by likelihood,
    then damped Newton steps on (softmax weights, log rates) with a finite-difference Hessian of the exact gradient."""
    t = np.asarray(t, float); ev = np.asarray(ev, bool)
    ok = np.isfinite(t)
    t, ev = t[ok], ev[ok]
    keep = t > t0
    x, d = t[keep] - t0, ev[keep].astype(float)
    n, ne = len(x), int(d.sum())
    if ne < 2 * k:
        return None
    rng = np.random.default_rng(seed)
    best = None
    mean_ev = x.sum() / max(ne, 1)
    for s in range(starts):
        if s == 0:
            lam = 1 / (mean_ev * np.geomspace(0.1, 10, k)) if k > 1 else np.array([1 / mean_ev])
        else:
            lam = 1 / (mean_ev * np.sort(np.exp(rng.uniform(np.log(0.03), np.log(30), k))))
        w = np.full(k, 1 / k)
        ll_old = -np.inf
        for _ in range(em_iter):
            ll, r = _ll_r(x, d, w, lam)
            w = np.clip(r.mean(0), 1e-12, None); w /= w.sum()
            lam = np.clip((r * d[:, None]).sum(0) / np.maximum((r * x[:, None]).sum(0), 1e-12), 1e-9, 1e4)
            if ll - ll_old < 1e-10 * abs(ll):
                break
            ll_old = ll
        ll, _ = _ll_r(x, d, w, lam)
        if best is None or ll > best[0]:
            best = (ll, w.copy(), lam.copy())
    _, w, lam = best
    o = np.argsort(-lam); w, lam = w[o], np.maximum(lam[o], 1e-9)
    th = np.concatenate([np.log(np.maximum(w[1:], 1e-300) / w[0]), np.log(lam)])
    ll, g = _grad(x, d, th, k)
    with np.errstate(all="ignore"):
        for _ in range(newton_iter):
            if np.linalg.norm(g) < 1e-7 * max(n, 1):
                break
            h = 1e-5
            H = np.empty((len(th), len(th)))
            for j_ in range(len(th)):
                e = np.zeros_like(th); e[j_] = h
                H[:, j_] = (_grad(x, d, th + e, k)[1] - _grad(x, d, th - e, k)[1]) / (2 * h)
            H = (H + H.T) / 2
            if not np.all(np.isfinite(H)):
                break
            ev_max = np.linalg.eigvalsh(H).max()
            if ev_max >= 0:                                 # Levenberg-Marquardt: make H negative definite -> ascent step
                H = H - (ev_max + 1e-6 * max(1.0, np.abs(np.diag(H)).max())) * np.eye(len(th))
            step = -np.linalg.solve(H, g)
            for _h in range(40):
                ll_new, g_new = _grad(x, d, th + step, k)
                if np.isfinite(ll_new) and ll_new >= ll - 1e-10:
                    th, ll, g = th + step, ll_new, g_new
                    break
                step /= 2
            else:
                break
    w, lam = _unpack(th, k)
    o = np.argsort(-lam); w, lam = w[o], lam[o]
    lw = np.log(np.maximum(w, 1e-300)) + lam * t0          # undo the truncation reweighting (p'_k ~ p_k exp(-l_k t0)),
    w0 = np.exp(lw - lw.max()); w0 /= w0.sum()              # in log space (no overflow for large l_k t0)
    npar = 2 * k - 1
    gn = float(np.linalg.norm(g))
    return dict(k=k, t0=t0, w=w0, lam=lam, mean_s=1 / lam, ll=ll, n=n, events=ne, aic=2 * npar - 2 * ll,
                bic=npar * np.log(n) - 2 * ll, grad_norm=gn, converged=gn < 1e-6 * max(n, 1), t_max=float(t[keep].max()))


def mix_surv(fit, t):
    """Model S(t) of a fitted mixture (original scale; for t < t0 the curve is the extrapolation of the fit)."""
    t = np.asarray(t, float)
    return (fit["w"][None, :] * np.exp(-np.outer(t, fit["lam"]))).sum(1)


def mix_surv_trunc(fit, t):
    """Model S(t | T > t0) for comparison with a Kaplan-Meier curve of the truncated stays (valid for t >= t0 only)."""
    return mix_surv(fit, t) / mix_surv(fit, [fit["t0"]])[0]


def bout_criterion(fit, i=None, ident=10.0):
    """Threshold t_c that minimises the expected misassigned share for the split {components 0..i} | {i+1..k-1}
    (default i = k - 2: the slowest component = lingering vs. all faster ones). k = 2: closed form of Slater & Lester;
    k >= 3: the same minimisation, solved numerically. Returns t_c (s), the expected shares misassigned (fast stays longer
    than t_c, slow stays shorter; shares of the untruncated model population) and `degenerate` = True (t_c = nan) when
    the split is not two processes: rates within a factor 2, a weight < 1 %, no interior minimum, or the slow mean
    beyond `ident` x the longest observed stay (rate not identified, see the module docstring)."""
    nan = dict(tc=float("nan"), fast_above=float("nan"), slow_below=float("nan"), degenerate=True)
    k = fit["k"]
    if k < 2:
        return nan
    i = k - 2 if i is None else i
    wf, lf = fit["w"][: i + 1], fit["lam"][: i + 1]
    ws, ls = fit["w"][i + 1:], fit["lam"][i + 1:]
    if lf.min() / ls.max() < 2 or min(wf.sum(), ws.sum()) < 0.01 or fit["w"][i] < 0.01 or fit["w"][i + 1] < 0.01:
        return nan
    if "t_max" in fit and 1 / ls.min() > ident * fit["t_max"]:
        return nan
    if k == 2:
        tc = float(np.log(wf[0] * lf[0] / (ws[0] * ls[0])) / (lf[0] - ls[0]))
    else:                                                   # dM/dt = sum_slow w l e^(-l t) - sum_fast w l e^(-l t)
        dM = lambda t_: float((ws * ls * np.exp(-ls * t_)).sum() - (wf * lf * np.exp(-lf * t_)).sum())
        if dM(0.0) >= 0:
            return nan
        hi = 1.0
        while dM(hi) < 0 and hi < 1e7:
            hi *= 2
        if dM(hi) < 0:
            return nan
        lo_ = 0.0
        for _ in range(200):
            mid = (lo_ + hi) / 2
            lo_, hi = (mid, hi) if dM(mid) < 0 else (lo_, mid)
        tc = (lo_ + hi) / 2
    if not np.isfinite(tc) or tc <= 0:
        return nan
    return dict(tc=tc, fast_above=float((wf * np.exp(-lf * tc)).sum()),
                slow_below=float((ws * (1 - np.exp(-ls * tc))).sum()), degenerate=False)


def _reverse_km_sampler(t, ev, rng):
    """Sampler for censoring times: Kaplan-Meier of the censoring times (censored stays are the 'events', observed ends
    the 'censored' ones). Mass left beyond the last censoring time = never censored (inf)."""
    K = km(t, ~np.asarray(ev, bool))
    if len(K["u"]) == 0:
        return lambda m: np.full(m, np.inf)
    p = -np.diff(np.concatenate([[1.0], K["S"]]))
    p = np.append(p, max(K["S"][-1], 0.0))
    vals = np.append(K["u"], np.inf)
    p = p / p.sum()
    return lambda m: rng.choice(vals, size=m, p=p)


def lrt_one_vs_two(t, ev, t0=0.0, B=199, seed=0, starts=8):
    """Is there a slow (lingering) process at all? LR = 2 (ll_2 - ll_1), p value by parametric bootstrap under the
    one-process model (same n, censoring from the reverse Kaplan-Meier); observed and bootstrap fits use the same number
    of starts (fewer starts in the bootstrap made the test anti-conservative: 6.2 % rejections at alpha 0.05, review
    23.11.). Returns dict with lr, p, B and the fits; nan if a model cannot be fitted."""
    t = np.asarray(t, float); ev = np.asarray(ev, bool)
    keep = t > t0
    t, ev = t[keep], ev[keep]
    f1, f2 = fit_expmix(t, ev, 1, t0, starts=starts), fit_expmix(t, ev, 2, t0, starts=starts)
    if f1 is None or f2 is None:
        return dict(lr=float("nan"), p=float("nan"), B=0, fit1=f1, fit2=f2)
    lr = 2 * (f2["ll"] - f1["ll"])
    rng = np.random.default_rng(seed)
    cens = _reverse_km_sampler(t - t0, ev, rng)
    exceed, done = 0, 0
    for b in range(B):
        T = rng.exponential(1 / f1["lam"][0], len(t))
        C = cens(len(t))
        tb, eb = np.minimum(T, C) + t0, T <= C
        g1, g2 = fit_expmix(tb, eb, 1, t0, starts=starts, seed=b + 1), fit_expmix(tb, eb, 2, t0, starts=starts, seed=b + 1)
        if g1 is None or g2 is None:
            continue
        done += 1
        exceed += 2 * (g2["ll"] - g1["ll"]) >= lr
    return dict(lr=float(lr), p=(1 + exceed) / (1 + done), B=done, fit1=f1, fit2=f2)
