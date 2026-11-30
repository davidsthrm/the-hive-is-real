# Survival analysis – how it works and why (as of 30.11.2026)

This is the plain-language home for the statistics of Phases 5–6:
- how a dwell time becomes a survival curve
- how τ is found
- how the share of lingering stays is computed
- why each method was chosen instead of the alternative

Each block ends with a **Sprechsatz** (German, two sentences for the Q&A).

Where the rest lives:
- **Maths:** `src/tuersteher/survival.py` (docstring).
- **Runs:** `scripts/40_survival.py` (τ) and `scripts/50_share.py` (share per window).
- **Literature and rules D1–D6:** [research_lingering.md](../research/research_lingering.md) §3–4.
- **Numbers:**
  - τ: `reports/survival/…_fr1_40_fp40/summary.md`, P1 tracks on the 65 non-test 2123 sequences.
  - Shares: `reports/share/…__tau4.5_final_C3/summary.md`.
- **Upstream:** [models.md §0](models.md) (detector), [tracking.md §0.5](tracking.md) (tracks → stays, including how a start and an end are typed).

The stay typing used throughout is the one of decision 115: fragment rule, slit band 1.5 bee lengths, front-edge band 1 bee length. The audit that led to it is decision 114.

## 1. Why survival analysis at all: censoring
A **stay** runs from the first to the last frame a bee's mask centroid is on the board. For many stays we do not see both ends.

**Right-censored:** the end is not seen, so the stay lasted *at least* t. An end counts as seen only with positive evidence ([tracking.md §0.5](tracking.md)): the bee vanished in the slit band, left over the front edge, or crossed the board line. Everything else is censored:
- a **fragment**: the track broke and another piece starts or ends within 1 s and 1 bee length, so the bee is most likely still there
- a crowd, a `lost` track on the open board (D5, decision 83), the image side, the clip end

On the 65 non-test 2123 sequences:
- 35,433 predicted stays
- 29,136 of them end as fragments, 1,267 in a crowd, 515 lost
- 1,569 are seen entering the hive, 2,191 leave over the front edge or the board line

**Start not seen:** the bee was already there at clip start, the piece continues a fragment, it came out of a crowd, or it came in at the image side. We do not know how long it had already stayed. In survival terms the stay would be left-truncated with an unknown entry age, which Kaplan–Meier cannot use (Kaplan & Meier 1958, p. 463). So **D4** leaves these stays out of the curve and the τ fit: 31,007 stays, 29,006 of them fragment starts. The rest are called **arrivals**: 4,426 stays that came out of the hive, walked or flew onto the board, crossed the board line, or `appeared` on the board with no other piece nearby.

**Left truncation at t0 = 0.25 s:** stays this short cannot be told from detector flicker. The stay extraction bridges gaps up to 0.25 s, and no hand-clicked stay is shorter than 0.68 s. Of the arrivals, 1,336 are this short, and 324 of those last a single frame. They are dropped, and the fit is done *conditional on t > t0*. That is exact for exponentials, because they are memoryless (survival.py).

**Why not just count finished stays?** If only stays with a seen end are counted, long stays drop out more often, because they are more likely to break, hit a crowd or reach the clip end. The share of long stays then comes out far too small. Default ByteTrack with every track end counted as the end gives 0.18 lingering on V1, against 0.92 by hand (`reports/tracking/naive_baseline/`, τ 4.5 s). Counting censored stays as ended at their last sighting turns every break into a short stay, which is the same bias. Survival analysis uses the censored stay for exactly what we know, "it lasted at least t", and no more.

> **Sprechsatz:** Bei vielen Bienen sehen wir das Ende nicht – die Spur reißt in einer Traube ab, oder der Clip hört auf. Wir zählen sie deshalb nicht als „kurz“, sondern als „mindestens so lang“; genau dafür ist Survival-Analyse gemacht.

## 2. Kaplan–Meier: the survival curve
**S(t)** = the probability that a stay lasts longer than t. Kaplan & Meier (1958) estimate it step by step at every observed end time u:

S(t) = Π over u ≤ t of (1 − d_u / n_u)

- n_u = stays still running just before u (**at risk**)
- d_u = stays ending at u

A censored stay counts in n_u as long as it was seen. It then leaves the risk set without counting as an end.

**Small example:** 5 stays of 2, 3+, 4, 6+ and 8 s (+ = censored).

| time | at risk | ends | S |
|---|---|---|---|
| 2 s | 5 | 1 | 4/5 = 0.8 |
| 3 s | one leaves censored, no step | | 0.8 |
| 4 s | 3 | 1 | 0.8 × 2/3 = 0.53 |
| 8 s | 1 | 1 | 0 |

Counting only seen ends would have given "2 of 3 finished stays are ≤ 4 s". Kaplan–Meier uses the 3+ and 6+ stays as well.

**Assumption:** censoring is independent of the remaining stay. In words: a bee whose track breaks would have stayed as long as a comparable bee that stayed visible. For breaks this is doubtful, because long stays break more often (Rodriguez et al. 2022), and the data alone cannot test it (Kaplan & Meier 1958, §3.2). That is why:
- D5 is reported both ways: lost = censored (primary) and lost = ended (sensitivity).
- The estimator's error is measured against hand-clicked clips (§7).

**Uncertainty:** the **Greenwood** formula gives the variance of S(t), assuming independent stays. Plotted bands use it on the log(−log S) scale, so they stay inside [0, 1]. Every reported interval, though, comes from the **cluster bootstrap over sequences** (§6). Stays of the same sequence share light, crowding and partly the same bees, so they are not independent.

**Why not the alternatives:**
- **Nelson–Aalen** estimates the cumulative hazard and gives essentially the same curve. Kaplan–Meier reads S(τ), our share, directly.
- **Cox regression** estimates how covariates change the leaving rate. We have no covariate question.
- **A purely parametric curve** (the mixture of §3) depends on its model. Kaplan–Meier is model-free and serves as the check of the fit (§4).

> **Sprechsatz:** Kaplan–Meier rechnet Schritt für Schritt: Von den Bienen, die bis t noch da sind, wie viele gehen jetzt? Eine zensierte Biene zählt mit, solange wir sie sehen, und fällt dann einfach aus dem Nenner – ohne als „gegangen“ zu zählen.

## 3. The two-process model: passing and lingering
**Idea (Sibly, Nott & Fletcher 1990):** suppose bees come from two kinds of behaviour, each with a constant per-second probability of leaving. Then the stay lengths are a mixture of two exponentials:

S(t) = p · e^(−t / m_fast) + (1 − p) · e^(−t / m_slow)

A constant leaving probability (memoryless) is the simplest model of a process and the standard one in bout analysis (Sibly 1990; Langton et al. 1995).

**Fit by maximum likelihood (Langton, Collett & Sibly 1995):** p, m_fast and m_slow are chosen so that the observed stays are most probable. Each finished stay contributes its density f(t). Each censored stay contributes its survival S(t), "it lasted at least t". The fit is solved by EM and polished by Newton steps (survival.py).

**Why not curve fitting** (Sibly's original: a line through binned log frequencies): it depends on the bin width, cannot use censored stays, and gives no likelihood for the test in §5.

**Result** (P1 tracks, 3,090 arrivals > 0.25 s, 844 seen ends):

| process | weight | mean |
|---|---|---|
| passing | 0.235 | 1.64 s |
| lingering | 0.765 | 72.2 s |

**Why exponentials and not Weibull or log-normal:** the exponential mixture has a mechanistic meaning (two behaviours, each with a constant leave rate) and a closed-form criterion for τ. Other shapes were not fitted.

Three exponentials fit better again (BIC, §5): weights 0.13 / 0.26 / 0.61, means 0.47 s / 6.9 s / 132 s. The 0.47-s component is most likely short track pieces, not behaviour. So the two-process model is an approximation, which is why τ is shown with its sensitivity (§4) and why the whole curve is shown.

> **Sprechsatz:** Wir nehmen an, es gibt zwei Sorten Aufenthalte, jede mit konstanter „Abflugwahrscheinlichkeit“ pro Sekunde: Durchgänger (im Mittel 1,6 s, ein Viertel) und Verweiler (im Mittel 72 s, drei Viertel). Die Mischung wird per Maximum Likelihood geschätzt – zensierte Aufenthalte zählen dabei als „mindestens t“.

## 4. τ: where passing ends and lingering begins
**Criterion (Slater & Lester 1982, via Sibly et al. 1990):** τ is the duration at which a stay is **equally likely to come from either process**. There the two weighted densities cross: p · f_fast(τ) = (1 − p) · f_slow(τ). Shorter stays are more likely passing, longer ones lingering.

This τ **minimises the number of misassigned stays** (fast stays longer than τ plus slow stays shorter than τ). Closed form: t_c = ln(N_f λ_f / (N_s λ_s)) / (λ_f − λ_s). Figure: `reports/slides/tau_why.png`, the probability "lingering" against t, 50 % exactly at τ.

**Result:** τ = 4.37 s, 95 % cluster-bootstrap interval [2.73, 6.94] (500 of 500 resamples identified two processes). Rounded to the 0.5-s grid: **4.5 s** (decision 115).

Expected misassignment at τ:
- 1.6 % of all stays are fast but longer than τ
- 4.5 % are slow but shorter than τ

**Sensitivity:** the interval only covers sampling noise for this model. Across modelling choices τ moves between 0.8 and 20.3 s, so the whole curve is always shown next to τ.

| setting | τ |
|---|---|
| t0 = 0.5 s | 6.8 s |
| lost = ended | 3.9 s |
| sunny / even light | 4.7 / 4.2 s |
| three processes, slowest against the rest | 15.4 s |
| t0 = 0, two processes | 0.9 s |
| t0 = 0, three processes | 5.4 s |

With t0 = 0, the 1,336 pieces ≤ 0.25 s enter the fit and the fast process becomes detector flicker. The cut then separates flicker from bees, not passing from lingering. With three processes (flicker, passing, lingering), the lingering boundary is 5.4 s, close to 4.5 s.

**Why not a literature value:** none exists for a landing board (research_lingering.md Q3). The literature only gives bounds:
- Inspected foragers take 1–5 s, which straddles τ.
- Guard bouts have means of ~13–40 s (Moore et al. 1987), which lie clearly on the lingering side.

**Reading the log-survivor plot** (`km_logsurvivor.png`): it shows log S(t) against t. One exponential is a straight line (slope = −1/mean). Two processes give a **"broken stick"**: a steep part at the start (passing bees leave fast) that bends into a shallow line (only lingerers are left). τ lies near the bend.

Sibly et al. warn against *fitting* lines to this plot, because its points are cumulative and not independent. We fit by maximum likelihood and use the plot only to look at the shape.

> **Sprechsatz:** τ ist die Dauer, bei der ein Aufenthalt gleich wahrscheinlich Durchgänger oder Verweiler ist – dort schneiden sich die beiden Verteilungen, und dort ordnen wir die wenigsten Aufenthalte falsch zu. Bei uns 4,5 s, mit Intervall 2,7–6,9 s; weil das am Modell hängt, zeigen wir die ganze Kurve.

## 5. Are there really two processes? Likelihood ratio, bootstrap, BIC
- **Likelihood ratio (LR):** how much better two processes explain the stays than one. LR = 2 (log-likelihood_2 − log-likelihood_1) = 641.
- **Why a bootstrap p value:** the textbook chi-square distribution of LR does not hold here. The one-process model sits on the edge of the two-process model (p = 0 or 1, and the second mean is then undefined). So we:
  1. simulate 199 data sets from the fitted one-process model, with censoring drawn like the real one (reverse Kaplan–Meier, Efron 1981)
  2. refit both models on each data set
  3. count how often the simulated LR reaches 641 (McLachlan 1987)

  None did, so p = 1/200 = 0.005, the smallest value 199 resamples can give.
- **AIC / BIC:** −2 log-likelihood plus a penalty per parameter (BIC: ln n per parameter); lower is better. BIC is 7,453 for one process, 6,828 for two and 6,776 for three.
- **Why BIC does not decide k:** with thousands of stays, BIC rewards any shape that is not exactly exponential; here short track pieces become a third "process". The registered rule (D2 c) asks whether a lingering group exists and where it starts. So k = 2 is the model and k = 3 a sensitivity.
- **On hand stays (V1, 57 arrivals):** one process fits (LR 0, p 0.61). The judgment-chosen crowded clip has almost no passers-by, so it cannot confirm τ.

> **Sprechsatz:** Zwei Prozesse erklären die Daten viel besser als einer; weil der Standardtest hier nicht gilt, simulieren wir 199-mal „es gibt nur einen Prozess“ – keine Simulation kam an den echten Wert heran (p = 0,005).

## 6. Uncertainty: the bootstrap
**Bootstrap** (Efron):
1. Draw a new data set of the same size *with replacement* from the observed units.
2. Recompute the number.
3. Repeat hundreds of times. The middle 95 % of the results is the interval.

No formula is needed, and it works for any number (AP, τ, a share).

**Which units are resampled decides the interval.** The units must be independent:
- **Frames** (Level 1, 2,000 resamples within each light phase): bees in one frame are correlated, frames far apart much less.
- **Sequences** (Phases 5–6, 500 resamples, "cluster bootstrap"): all stays of one 30-s sequence share light and crowding and partly the same bees. Resampling single stays would pretend thousands of independent observations and make the interval too narrow.

**Why not an analytic interval:** Greenwood (KM) and binomial intervals assume independent stays. τ is a function of three fitted parameters with no simple variance formula.

**What the interval does not cover:**
- modelling choices (k, t0, D5): those are the sensitivity rows (§4)
- the estimator's own error: measured on hand-clicked clips (§7)
- beyond this data: there is only one colony, at the end of August. The interval is about these recordings, not about bees in general.

> **Sprechsatz:** Unsicherheit schätzen wir durch Neuziehen: 500-mal ganze Sequenzen mit Zurücklegen ziehen und alles neu rechnen. Ganze Sequenzen, weil Aufenthalte derselben 30 s nicht unabhängig sind – sonst wäre das Intervall zu schmal.

## 7. The share of lingering stays: what exactly is reported
**Share = S(τ)** from Kaplan–Meier: the probability that a stay lasts longer than τ, with censored stays handled as in §2.

On the whole recordings (`scripts/50_share.py`, τ 4.5 s) there are three versions:

| version | 2123 | 2125 | note |
|---|---|---|---|
| **(a)** arrivals longer than 0.25 s, lost = censored | **0.77 [0.75, 0.79]** (n 3,591) | 0.81 [0.75, 0.86] (n 538) | the headline: same population as the τ fit |
| **(a0)** all arrivals | 0.66 | 0.72 | flicker-length pieces count as passers-by |
| **(b)** all stays, unknown starts counted as right-censored | 0.95 | | a scorer comparison number only; it treats continuations as fresh arrivals and is biased upward |

**How wrong the estimator is:** hand-clicked clips measure the error of (a) as model minus hand, in percentage points.

| clip | error |
|---|---|
| V1, val 2123 | −9 [−22, +4] |
| T1, test 2123 | −14 [−24, −3] |
| T3, test 2125 | +3 [−14, +18] |

The test clips were scored with the finished typing after the first test ([test_results.md](../results/test_results.md) §0). In 2123 the model under-estimates the share.

**Share of stays ≠ share of bees you see.** A lingerer stays ~44× longer than a passer-by, so it fills many more frames. With weights 0.235 / 0.765 and means 1.6 / 72 s, ~99 % of the bee-seconds on the board belong to lingerers (length-biased sampling). So "77 % of arrivals linger" and "almost every bee in a photo is a lingerer" are both true. The slide reports arrivals, because that is what the beekeeper's question ("who stays?") counts.

**Per 5-min window (D6):** each stay belongs to the window in which it starts. That way a stay is counted once, and a window's number is known as soon as its arrivals are.
- 2123: 8 windows, share 0.74–0.83, no trend.
- 2125: 0.78 and 0.82.

**Why 5 min:** guards respond to induced robbing within 15 min (Couvillon et al. 2008), so a window should be shorter than that. With ~120–150 predicted arrivals per minute in 2123 (fragment-inflated), 1-min windows would also have enough stays. So 5 min is a readability choice for the beekeeper, not a sample-size limit.

**Restricted mean dwell time up to L = 30 s:** the area under S(t) from 0 to L, i.e. the mean stay if every stay were cut at L (Royston & Parmar 2013). It is 19.3 s, with S(30 s) = 0.51.
- A plain mean is undefined when the longest stays are censored (Kaplan & Meier 1958, §2.3).
- The median ignores how long the long stays are.
- L = 30 s is the length of one sequence and of the scored V1 window.

> **Sprechsatz:** Der Anteil ist S(τ): die Wahrscheinlichkeit, dass ein Aufenthalt länger als 4,5 s dauert – 77 % der Ankünfte in 2123. Das ist nicht dasselbe wie „77 % der Bienen auf dem Foto“: Verweiler bleiben vielfach länger und machen deshalb fast alle Bienen aus, die man in einem Standbild sieht.

## 8. Known weak points (for the Discussion slide)
- **Censoring is high:** 73 % of the 2123 arrivals and 83 % of the 2125 arrivals are censored. Most censored ends are breaks after which the bee goes on as a new piece (2123: 2,345 of 2,625). Only 40 / 33 / 37 % of the hand-clicked bees are mostly tracked (one track covers ≥ 80 % of the stay), and a stay falls into a median of 4–5 pieces. Better tracking through crowds is the only way to lower censoring.
- **Independence is violated:** breaks are more likely the longer a bee stays, so the Kaplan–Meier assumption holds only approximately. The resulting error is what the clip errors in §7 measure.
- **The fragment rule decides identity by proximity:** a piece starting within 1 s and 1 bee length of an end is treated as the same bee, so the end is censored and the start is no arrival. If it was another bee (for example one coming out of the hive next to it), an arrival is missed. That changes n more than the share.
- **Take-off from the middle of the board is censored:** only the slit band, the front-edge band and the board line give seen ends. By hand on V1, 8 of 80 seen exits were take-offs, 57 went into the hive and 15 walked off the front edge.
- **τ depends on the model:** it ranges from 0.8 to 20.3 s across settings (§4), and BIC prefers three processes.
- **2125 is one other setup:** all distances are in bee lengths (60 px instead of 40 px). The track-end depth below the slit lies at 0.74–1.32 bee lengths along the whole hive width (geometry check from track ends, no labels), inside the 1.5-bee band. Nothing was tuned per position or on 2125.
- **One colony, one late-summer day:** 32.5 min of non-test 2123 for τ, plus one other setup.
