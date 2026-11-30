# Survival analysis – how it works and why (as of 24.11.2026)

Plain-language home for the statistics of Phases 5–6: how a dwell time becomes a survival curve, how τ is found, how the share of lingering stays is computed, and why each method instead of the alternative. Each block ends with a **Sprechsatz** (German, two sentences for the Q&A). The maths: `src/tuersteher/survival.py` (docstring); the run: `scripts/40_survival.py` (τ) and `scripts/50_share.py` (share per window); literature and the rules D1–D6: [research_lingering.md](../research/research_lingering.md) §3–4; numbers: `reports/survival/…/summary.md` (24.11., P1 on the 65 non-test 2123 sequences). Upstream: [models.md §0](models.md) (detector), [tracking.md §0](tracking.md) (tracks → stays).

## 1. Why survival analysis at all: censoring
A **stay** runs from the first to the last frame a bee's mask centroid is on the board. For many stays we do not see both ends:
- **Right-censored** = the end is not seen, the stay lasted *at least* t: the clip ends, the bee walks into a crowd and its track is lost, it leaves through the image side, or its track is `lost` on the open board (D5, decision 83). 12,888 of 23,213 predicted stays end in a crowd.
- **Start not seen** (the bee was already there at clip start, came out of a crowd, came in at the image side): we do not know how long it had already stayed. In survival terms the stay would be left-truncated with an unknown entry age, which Kaplan–Meier cannot use (Kaplan & Meier 1958, p. 463). So **D4** leaves these stays out of the curve and the τ fit (15,500 of 23,213). The rest are called **arrivals** (7,713: landed or walked on, came out of the hive, or `appeared` on the board).
- **Left truncation at t0 = 0.25 s:** stays this short cannot be told from detector flicker (the stay extraction bridges gaps up to 0.25 s, and no hand-clicked stay is shorter than 0.68 s). They are dropped, and the fit is done *conditional on t > t0*, which is exact for exponentials because they are memoryless (survival.py).

**Why not just count finished stays?** If only stays with a seen end are counted, long stays drop out more often (they are more likely to hit a crowd or the clip end), so the share of long stays comes out too small: the naive tracker gave 0.04 instead of ~0.6 on V1 ([qa_prep.md §4](../presentation/qa_prep.md); that was the default tracker before P1; with P1 and every lost track counted as ended it is 0.07 vs. 0.63, `reports/tracking/naive_baseline/`). If censored stays are counted as ended at their last sighting, every lost bee becomes a short stay: same bias. Survival analysis uses the censored stay for exactly what we know, "it lasted at least t", and no more.

> **Sprechsatz:** Bei vielen Bienen sehen wir das Ende nicht – sie verschwinden in einer Traube oder der Clip hört auf. Wir zählen sie deshalb nicht als „kurz“, sondern als „mindestens so lang“; genau dafür ist Survival-Analyse gemacht.

## 2. Kaplan–Meier: the survival curve
**S(t)** = probability that a stay lasts longer than t. Kaplan & Meier (1958) estimate it step by step at every observed end time u:
S(t) = Π over u ≤ t of (1 − d_u / n_u), with n_u = stays still running just before u (**at risk**) and d_u = stays ending at u.
A censored stay counts in n_u as long as it was seen and then simply leaves the risk set without counting as an end.

Small example: 5 stays of 2, 3+, 4, 6+, 8 s (+ = censored). At 2 s: 5 at risk, 1 ends → S = 4/5 = 0.8. At 3 s one leaves censored (no step). At 4 s: 3 at risk, 1 ends → S = 0.8 × 2/3 = 0.53. At 8 s: 1 at risk, 1 ends → S = 0. Counting only seen ends would have given "2 of 3 finished stays are ≤ 4 s"; Kaplan–Meier uses the 3+ and 6+ stays as well.

**Assumption:** censoring is independent of the remaining stay ("a bee that vanishes in a crowd would have stayed as long as a comparable bee that stayed visible"). For lost tracks this is doubtful: long stays break more often (Rodriguez et al. 2022), and the data alone cannot test it (Kaplan & Meier 1958, §3.2). That is why D5 is reported both ways (lost = censored, primary; lost = ended, sensitivity) and why the hand-clicked V1 clip is the check.

**Uncertainty:** the **Greenwood** formula gives the variance of S(t) assuming independent stays; plotted bands use it on the log(−log S) scale so they stay inside [0, 1]. Every reported interval, though, comes from the **cluster bootstrap over sequences** (§6), because stays of the same sequence share light, crowding and partly the same bees, so they are not independent.

**Why not the alternatives:** Nelson–Aalen estimates the cumulative hazard and gives essentially the same curve; Kaplan–Meier reads S(τ), our share, directly. Cox regression estimates how covariates change the leaving rate; we have no covariate question. A purely parametric curve (the mixture of §3) depends on its model; Kaplan–Meier is model-free and serves as the check of the fit (§4).

> **Sprechsatz:** Kaplan–Meier rechnet Schritt für Schritt: Von den Bienen, die bis t noch da sind, wie viele gehen jetzt? Eine zensierte Biene zählt mit, solange wir sie sehen, und fällt dann einfach aus dem Nenner – ohne als „gegangen“ zu zählen.

## 3. The two-process model: passing and lingering
**Idea (Sibly, Nott & Fletcher 1990):** if bees come from two kinds of behaviour, each with a constant per-second probability of leaving, the stay lengths are a mixture of two exponentials:
S(t) = p · e^(−t / m_fast) + (1 − p) · e^(−t / m_slow).
"Constant leaving probability" (memoryless) is the simplest model of a process and the standard one in bout analysis (Sibly 1990; Langton et al. 1995).

**Fit by maximum likelihood (Langton, Collett & Sibly 1995):** p, m_fast, m_slow are chosen so that the observed stays are most probable: each finished stay contributes its density f(t), each censored stay its survival S(t) ("it lasted at least t"). Solved by EM, polished by Newton steps (survival.py). **Why not curve fitting** (Sibly's original: a line through binned log frequencies): it depends on the bin width, cannot use censored stays, and gives no likelihood for the test in §5.

**Result (P1, 5,511 arrivals > 0.25 s, 2,536 seen ends):** passing weight 0.55, mean 3.2 s; lingering weight 0.45, mean 98 s.

**Why exponentials and not Weibull or log-normal:** the exponential mixture has a mechanistic meaning (two behaviours, each with a constant leave rate) and a closed-form criterion for τ. Other shapes were not fitted; three exponentials fit better again (BIC, §5: 0.4 s, 5.1 s, 172 s), and the 0.4-s component is tracker fragments, not behaviour. So the two-process model is an approximation, which is why τ is shown with its sensitivity (§4) and the share over τ 5–30 s.

> **Sprechsatz:** Wir nehmen an, es gibt zwei Sorten Aufenthalte, jede mit konstanter „Abflugwahrscheinlichkeit“ pro Sekunde: Durchgänger (im Mittel 3 s) und Verweiler (im Mittel 98 s). Die Mischung wird per Maximum Likelihood geschätzt – zensierte Aufenthalte zählen dabei als „mindestens t“.

## 4. τ: where passing ends and lingering begins
**Criterion (Slater & Lester 1982, via Sibly et al. 1990):** τ is the duration at which a stay is **equally likely to come from either process**: the two weighted densities cross, p · f_fast(τ) = (1 − p) · f_slow(τ). Shorter stays are more likely passing, longer ones lingering. This τ **minimises the number of misassigned stays** (fast stays longer than τ + slow stays shorter than τ); closed form t_c = ln(N_f λ_f / (N_s λ_s)) / (λ_f − λ_s). Figure: `reports/slides/tau_why.png` (probability "lingering" against t, 50 % exactly at τ).

**Result:** τ = 11.93 s, 95 % cluster-bootstrap interval [10.08, 14.21] → **12 s** (decision 88). Expected misassignment at τ: 1.3 % fast-but-longer, 5.1 % slow-but-shorter; the criterion weights both errors equally, so the share above τ (0.42) sits ~4 points below the lingering weight (0.45).

**Sensitivity:** the interval only covers sampling noise for this model. Across modelling choices τ moves: t0 0.5 s → 14.7 s; lost = ended → 8.6 s; three processes → 20 s; t0 0 → 5.4 s (single-frame flicker pulls the fast process down). Hence the share is always shown over τ 5–30 s next to τ = 12 s.

**Why not a literature value:** none exists for a landing board (research_lingering.md Q3). Literature only bounds it: inspected foragers 1–5 s, guard bouts with means of ~13–40 s (Moore et al. 1987), so the groups overlap around 10–60 s and 12 s lies at the low end of that overlap.

**Reading the log-survivor plot** (`km_logsurvivor.png`): log S(t) against t. One exponential is a straight line (slope = −1/mean). Two processes give a **"broken stick"**: a steep part at the start (passing bees leave fast) that bends into a shallow line (only lingerers left); τ lies near the bend. Sibly et al. warn against *fitting* lines to this plot because its points are cumulative and not independent; we fit by maximum likelihood and use the plot only to look at the shape.

> **Sprechsatz:** τ ist die Dauer, bei der ein Aufenthalt gleich wahrscheinlich Durchgänger oder Verweiler ist – dort schneiden sich die beiden Verteilungen, und dort ordnen wir die wenigsten Aufenthalte falsch zu. Bei uns 12 s, mit Intervall 10–14 s; weil das am Modell hängt, zeigen wir den Anteil auch für 5–30 s.

## 5. Are there really two processes? Likelihood ratio, bootstrap, BIC
- **Likelihood ratio (LR):** how much better two processes explain the stays than one: LR = 2 (log-likelihood_2 − log-likelihood_1) = 2,013.
- **Why a bootstrap p value:** the textbook chi-square distribution of LR does not hold here, because the one-process model sits on the edge of the two-process model (p = 0 or 1, the second mean then undefined). So we simulate 199 data sets from the fitted one-process model, with censoring drawn like the real one (reverse Kaplan–Meier, Efron 1981), refit both models and count how often the simulated LR reaches 2,013 (McLachlan 1987). None did → p = 1/200 = 0.005, the smallest value 199 resamples can give.
- **AIC / BIC:** −2 log-likelihood plus a penalty per parameter (BIC: ln n per parameter); lower is better. BIC 18,925 (one process) → 16,929 (two) → 16,777 (three). **Why BIC does not decide k:** with 5,511 stays BIC rewards any shape that is not exactly exponential (here: tracker fragments become a third "process"); the registered rule (D2 c) asks whether a lingering group exists and where it starts, so k = 2 is the model and k = 3 a sensitivity.
- **On hand stays (V1, 57 arrivals):** one process fits; the judgment-chosen crowded clip has almost no passers-by, so it cannot confirm τ.

> **Sprechsatz:** Zwei Prozesse erklären die Daten viel besser als einer; weil der Standardtest hier nicht gilt, simulieren wir 199-mal „es gibt nur einen Prozess“ – keine Simulation kam an den echten Wert heran (p = 0,005).

## 6. Uncertainty: the bootstrap
**Bootstrap** (Efron): draw a new data set of the same size *with replacement* from the observed units, recompute the number, repeat hundreds of times; the middle 95 % of the results is the interval. No formula needed, works for any number (AP, τ, a share).
- **Which units are resampled decides the interval:** units must be independent. Frames (Level 1, 2,000 resamples within each light phase): bees in one frame are correlated, frames far apart much less. **Sequences** (Phase 5–6, 500 resamples, "cluster bootstrap"): all stays of one 30-s sequence share light and crowding and partly the same bees. Resampling single stays would pretend 5,511 independent observations and make the interval too narrow.
- **Why not an analytic interval:** Greenwood (KM) and binomial intervals assume independent stays; τ is a function of three fitted parameters with no simple variance formula.
- **What the interval does not cover:** modelling choices (k, t0, D5): those are the sensitivity rows (§4). And only one colony, end of August: the interval is about these 32.5 min, not about bees in general.

> **Sprechsatz:** Unsicherheit schätzen wir durch Neuziehen: 500-mal ganze Sequenzen mit Zurücklegen ziehen und alles neu rechnen. Ganze Sequenzen, weil Aufenthalte derselben 30 s nicht unabhängig sind – sonst wäre das Intervall zu schmal.

## 7. The share of lingering stays: what exactly is reported
**Share = S(τ)** from Kaplan–Meier = the probability that a stay lasts longer than τ, with censored stays handled as in §2. Three versions (summary.md):
- **(a) arrivals longer than 0.25 s, lost = censored:** 0.42 [0.40, 0.45], the headline (decision 89; same population as the τ fit, decision 88 (2)).
- **(a0) all arrivals:** 0.37; flicker-length pieces count as passers-by.
- **(b) all stays, unknown starts counted as right-censored:** 0.77, a scorer comparison number only: two thirds of the predicted stays start in a crowd, and treating them as fresh arrivals inflates the share (review simulation: 0.26 → 0.62).

**Share of stays ≠ share of bees you see.** A lingerer stays ~30× longer than a passer-by, so it fills many more frames: with weights 0.55 / 0.45 and means 3.2 / 98 s, ~96 % of the bee-seconds on the board belong to lingerers (length-biased sampling). "42 % of arrivals linger" and "most bees in a photo are lingerers" are both true; the slide reports arrivals, because that is what the beekeeper's question ("who stays?") counts.

**Per 5-min window (D6, `scripts/50_share.py`):** each stay belongs to the window in which it starts (a stay is counted once, and a window's number is known as soon as its arrivals are). 8 windows, share 0.37–0.49, no trend. Why 5 min: guards respond to induced robbing within 15 min (Couvillon et al. 2008), so a window should be shorter than that; with ~210–280 predicted arrivals per minute (fragment-inflated), 1-min windows would also have enough stays, so 5 min is a readability choice for the beekeeper, not a sample-size limit (the "too sparse" argument of D6 came from counting guards, before we had stay counts).

**Restricted mean dwell time up to L = 30 s:** the area under S(t) from 0 to L = the mean stay if every stay were cut at L (Royston & Parmar 2013). A plain mean is undefined when the longest stays are censored (Kaplan & Meier 1958, §2.3); the median ignores how long the long stays are. L = 30 s is the length of one sequence and of the scored V1 window (the longest stretch a single clip shows from start to end); reported together with S(L). (L was not argued in the docs before 24.11.; this is the rationale behind the value.)

> **Sprechsatz:** Der Anteil ist S(τ): die Wahrscheinlichkeit, dass ein Aufenthalt länger als 12 s dauert – 42 % der Ankünfte. Das ist nicht dasselbe wie „42 % der Bienen auf dem Foto“: Verweiler bleiben 30-mal länger und machen deshalb fast alle Bienen aus, die man in einem Standbild sieht.

## 8. Known weak points (for the Discussion slide)
- **`appeared` counts as an arrival:** a track that restarts on the open board after a fragment break starts a "new" stay with an observed start (3,323 of 7,713 arrivals). Many are continuations of an earlier stay, so they add short stays and pull the share down (V1: −0.06 on arrivals, −0.14 on stays with an observed start). D4's "KM needs the observed start" is therefore only approximately met.
- **Censoring of lost tracks (D5) violates the independence assumption** in the direction "long stays get lost more often"; censoring is still the less biased choice (ended would turn every loss into a short stay: share 0.32 instead of 0.42 at τ 12.5 s), and both are reported.
- **The fast process is slower than the literature** (3.2 s vs. ~1 s for passing foragers in Sledevič et al. 2025, other camera and zone): part of "passing" is tracker fragments of lingering bees.
- **The slit rule types ends by position only** (`33_stays.py --hive-px`: an open end ≤ 25 px, 0.63 bee lengths, below the ROI top edge = entered the hive, an observed end). Into the hive vs. merely hidden cannot be told apart; the share depends strongly on it (V1: 0.57 at 25 px, 0.89 at 15 px, hand 0.63; decisions 104–107). In 2125 the rule fires far less (18 % of arrivals vs. 43 % in 2123; 11 % vs. 44 % by hand on T3), which is most of why 81 % of its arrivals are censored (`reports/tracking/end_types/`, `scripts/57_end_types.py`, 29.11., after the test, descriptive).
- **One colony, one late-summer day, 32.5 min** of non-test video; 2125 tests one other setup.
