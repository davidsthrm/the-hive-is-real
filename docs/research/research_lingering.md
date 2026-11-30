# Research: Lingering

What "lingering" on the landing board means, what the literature says about it, how we measure it, and the design decisions D1–D6 that the annotation policy, the threshold τ and the evaluation build on.

Source: Notion page "Research: Lingering", exported 10.11.2026 (findings and definition final as of 05.11.2026, based on 7 core sources read in full).
Labels: **[V]** verified = stated in a core source · **[S]** synthesis = our own conclusion, not stated in any source · **[O]** open.

## 1. Question and why it matters

- **Goal:** an operational definition of lingering for the annotation policy, the threshold τ and the evaluation.
- **Scope:** we measure *whether* and *how long* bees stay, not *what* they do. Behaviours (guarding, fanning, …) only explain why the share of lingering bees is useful to the beekeeper; behaviour analysis is out of scope (decision #4).
- **Research questions** (all answered 05.11.2026): Q1 why do bees stay · Q2 how long do they stay, and how long does passing through take · Q3 where does passing end and lingering begin (literature value vs. our own survival curve) · Q4 must a bee stand still to linger · Q5 which area counts, and does entering the hive end a stay · Q6 what can a beekeeper read from the share, over which time window.
- **Motivation [V]:** the entrance is the beekeeper's window into the colony without opening the hive (Sledevič et al. 2025). Staying bees are tied to defence and temperature regulation: guard numbers correlate with the colony's defensive response (Nouvian et al. 2016); after robbing was induced (sugar syrup at a neighbouring hive's entrance), guards responded within 15 min; the mean number of guards on a ~20 × 10 cm entrance platform rose from 1.9 to 2.3 (average over the time after induction), fights per guard rose about tenfold and guards became stricter (Couvillon et al. 2008); colonies differ in the size and persistence of their guard populations (Moore et al. 1987); fanning on the board regulates hive temperature (Sledevič et al. 2025).
- **Literature gap (as far as found):** entrance work counts entrance and exit events (Rodriguez et al. 2022) or classifies behaviour (Sledevič et al. 2025). No source reports continuous per-bee dwell times on the board, and none measures them with survival analysis. Measuring them is the project's contribution.

## 2. What lingering is (biology)

**Why bees stay (Q1) [V]**
- **Guarding:** a guard patrols the board and greets bees that land near the entrance (approach and antennation, 1–3 s). When not moving, guards stand with forelegs lifted, antennae forward, wings held away from the body (Moore et al. 1987). Only ~10–15 % of workers ever guard; guards are usually 2–3 weeks old and become foragers afterwards (Nouvian et al. 2016).
- **Fanning:** fanning bees stay stationary on the board, facing the entrance (Sledevič et al. 2025). A guarding bout could end with the guard joining a group of fanners on the board (Moore et al. 1987).
- **Washboarding:** periodic forward-backward movement scraping the board; exact purpose not fully understood (Sledevič et al. 2025).
- **Defence:** guards surround an intruder, the group moves together on the board and can fall onto the grass (Sledevič et al. 2025); guard–intruder fights happen on the entrance platform (Couvillon et al. 2008).
- **Resting, grooming, interacting, pheromone dispersal:** common enough on the board that Sledevič et al. (2025) needed a separate "background" class.
- **Delayed foragers:** guard inspections of arriving bees usually take 1–5 s and most inspected bees do not even stop, but some inspections last ≥ 30 s (Nouvian et al. 2016). Some returning foragers linger after landing or cross the board slowly on non-linear paths (Sledevič et al. 2025).

**How long they stay (Q2) [V]**
- **Passing through:** foragers moved at 100–300 px/s and stayed in the monitored zone **< 1 s on average** (camera 30 cm above the board, 50 fps, 1920 × 1080; Sledevič et al. 2025). Order of magnitude only; their board and zone differ from ours.
- **Arriving vs. leaving:** returning bees typically enter immediately; leaving bees can spend more time on the ramp (Rodriguez et al. 2022).
- **Inspected foragers:** usually 1–5 s, sometimes ≥ 30 s (Nouvian et al. 2016).
- **Guard bouts:** from first to last observed greeting; a bout ended when the guard entered the hive or joined the fanners. Mean bout length on the first guarding day: 0.22 ± 0.05 min (bees that guarded 1 day, N = 153) to 0.67 ± 0.14 min (bees that guarded 3 days, N = 17). **Most bouts < 1 min**; guards were seen many times within a 30-min observation. Most bees guarded < 1 day, some up to 6 consecutive days (Moore et al. 1987).
- **Defence events:** several seconds to several minutes (Sledevič et al. 2025).

**[S] Expected time scales:** passing ≈ 1 s · inspected forager 1–5 s, up to ≥ 30 s · guard bout mostly < 1 min (means ≈ 13–40 s) · defence seconds to minutes. Correction to the first version: guards do not sit on the board for hours; they come and go in short bouts, often back into the hive. So the two groups **overlap around 10–60 s** (τ will not be a clean cut → D2), and one guard can appear as several short stays (→ D3).

## 3. How to measure it

**Threshold between passing and lingering (Q3)**
- [V] **No published dwell-time threshold for a landing board was found** (a search result, not proof that none exists).
- [V] Closest prior work, Sledevič et al. (2025, Table 1), uses short time windows to *detect behaviours*, not to separate stays: foraging V > 100 px/s and T > 0.1 s; fanning displacement < 10 px over T > 1 s; washboarding V < 60 px/s, zero-crossing rate > 2 Hz, T > 2 s; defence T > 1 s, radius ≤ 2 bee lengths. Values "derived from observed bee behavior patterns". **Unclear** in the paper: the text says a forager crosses the zone *within* T seconds, but Table 1 gives T > 0.1 s.
- [V] **Two-process model (Sibly et al. 1990):** events from a fast and a slow random process give a mixture of two exponentials. Plot **log frequency**, not log survivorship, because the points are independent; a non-linear fit plus analysis of variance then tests whether two processes fit better than one. The criterion that minimises misassigned events (Slater & Lester 1982, cited via Sibly) is $t_c = \frac{1}{\lambda_f - \lambda_s}\ln\frac{N_f\lambda_f}{N_s\lambda_s}$. Some misassignment is unavoidable; the criterion only minimises it. Slater & Lester's abstract adds: "if misclassification is substantial, analysing behaviour in terms of bouts may not be useful" (checked 23.11., abstract only).
- [V] **Maximum likelihood instead of curve fitting:** Langton, Collett & Sibly (1995) fit the exponential mixture by maximum likelihood on the intervals themselves, compute the bout criterion from the estimates, and test with likelihood ratios whether the data occur in bouts (abstract; full text not accessible). The likelihood-ratio statistic for the number of mixture components has no chi-square null distribution; McLachlan (1987) estimates it by a parametric bootstrap (normal mixtures). [S] Our extensions: censored stays contribute S(t) instead of f(t); the bootstrap draws censoring times from the reverse Kaplan–Meier (resampling censored data: Efron 1981).
- [S] **Result (Phase 5, `scripts/40_survival.py`, stay typing of decision 115):** on 3,090 predicted arrivals longer than 0.25 s of the 65 non-test 2123 sequences, two processes fit clearly better than one (LR 641, bootstrap p 0.005; passing: weight 0.235, mean 1.6 s; lingering: weight 0.765, mean 72 s). **τ = t_c = 4.37 s → 4.5 s** (cluster-bootstrap interval 2.7–6.9 s; sensitivity across t0, D5, light and a third component 0.8–20.3 s). Share of arrivals longer than τ: 0.77 [0.76, 0.79]. The hand-clicked V1 stays (val, n = 57 arrivals) show one process only: the judgment-sampled crowded clip has almost no passing bees, so it cannot check τ. Numbers: `reports/survival/…/summary.md`.
- [S] Our analogue: dwell times = mixture of a fast process (passing) and a slow process (lingering). The two-process test answers "is there a lingering group at all"; $t_c$ gives τ. Unlike Sibly (intervals between events, frequency fit without censoring), our dwell times are censored, so the mixture is fitted by maximum likelihood with censored terms and compared with the Kaplan–Meier curve. Given the 10–60 s overlap, results are also reported over a range of τ (sensitivity analysis).

**Motion (Q4)**
- [V] Stationary: fanning bees move < 10 px over > 1 s and resting bees do not move (Sledevič et al. 2025); guards stand in their stance when not moving (Moore et al. 1987). Moving: guards patrol and quickly approach landing bees (Moore et al. 1987); washboarding and defence groups move across the board (Sledevič et al. 2025). Sledevič et al. use stillness to tell *which* behaviour a bee shows, not *whether* it stays.
- [S] A "must stand still" rule would exclude patrolling guards and washboarding bees, two main reasons to stay, and add a second threshold that depends on our camera and tracking jitter → D1.

**Space (Q5)**
- [V] Zone = configurable polygon over the landing board, set by hand per video; bees on the hive wall above the entrance are outside (Sledevič et al. 2025). Moore et al. (1987) end a guarding bout when the guard enters the hive. Rodriguez et al. (2022) classify each track by where it starts and ends relative to two reference lines (crossing = entering or leaving; start and end in the middle = "walking"; tracks staying at the border ignored; tracks < 5 frames discarded).
- [V] Borders are hard: near the edge bees are only partly visible and it is unclear where to stop tracking; much of what Rodriguez et al. (2022) excluded from their tracking evaluation were static bees close to the entrance or bees walking near the edge.
- [S] The critical place for us is the entrance hole, where guards sit and bees are half inside: the ROI border there decides whether they count. Without re-identification, a guard going in and out becomes several short stays.

**Survival-analysis pitfalls [V]**
- **Kaplan–Meier (KM)** estimates a survival curve from censored observations ("losses"). It assumes lifetimes are independent of the time of loss ("deserves careful scrutiny") and presupposes that the start of each lifetime is observed (Kaplan & Meier 1958, p. 457).
- **Late entry** is possible only if the age at entry is known; the data are then "censored on the right but truncated on the left" (p. 463).
- **Dependence cannot be tested from the data alone:** observed times and death/loss labels cannot show dependence between lifetimes and losses; an auxiliary variable is needed (§3.2).
- **Long tail:** if the longest observation is a loss, the curve is undefined beyond it; report the mean limited to a chosen time L together with P(L) instead of the mean (§2.3).
- **Tracking errors:** in 60 s of entrance video, 20 missed detections caused 10 track fragmentations and 12 identity switches. Leaving bees, which stay longer on the ramp, became unusable "noise" tracks more often than arriving bees (14 of 102 vs. 4 of 106), attributed to track interruptions (Rodriguez et al. 2022). ID switches break trajectories and distort derived measures (Sledevič et al. 2025).
- **Lecture frame** (slide 42): feature → metrics → data → methods; any metric is a distribution, so reporting only a mean underdelivers.

**[S] Consequences:** bees already on the board at run start have an unknown start, and KM late entry does not help because the age at entry is unknown → D4. A lost track is not independent of dwell time (long stays break more often): counting it as censored violates the KM assumption, counting it as "ended" biases dwell times low, and the dependence needs an outside check such as a hand-annotated clip → D5. Our continuous runs (37.5 min rec 2123, 10.5 min rec 2125) are long compared with expected stays, so censoring mainly comes from run starts/ends and lost tracks.

## 4. Operational definition v1 and decisions D1–D6 (05.11.2026)

The rules are fixed; values marked *(Phase N)* are set from our data later. D1–D6 = `decisions.md` #10–15; ROI = #16.

1. **Stay:** one continuous period in which a bee is inside the landing-board ROI. Starts in the first frame inside (after landing, walking in, or coming out of the hive); ends in the first frame outside (flies off, walks off the board, or enters the hive). Inside = mask centre in the ROI (annotation policy rule 2: centroid of the visible mask). ROI v1 (`config/roi.json`, #16): top border includes the hive slit, front edge + ~½ bee length, full image width.
2. **Re-linking (D3, #12):** if a track ends inside the ROI away from its border and a new track starts nearby shortly after, both are joined into one stay. *Max gap and distance: Phase 4.* A bee that entered the hive starts a new stay when it comes out. Why: unmarked bees cannot be re-identified reliably (listed as future work by Rodriguez et al. 2022).
3. **Lingering (D1 A, #10):** a stay longer than τ, however the bee moves; movement is not part of the rule. Why: Q4.
4. **Threshold τ (D2 c, #11):** estimated from our dwell times with the two-process model (Sibly et al. 1990), fitted so that censored stays are handled correctly; results also reported over a τ range. *Value: 4.5 s (fit 4.37 s [2.7, 6.9], decision 115; the earlier 12 s of decision 88 rested on the uncalibrated slit strip, decision 114).* Why: no literature value (Q3); groups overlap ~10–60 s (Q2).
5. **End of a run:** a stay still running when the run ends is censored (Kaplan & Meier 1958).
6. **Track lost on the board (D5 c, #14):** after re-linking, a remaining lost track is analysed twice, as censored and as "stay ended"; one hand-annotated clip checks which is closer to the truth. Why: longer stays are lost more often (Rodriguez et al. 2022), which breaks the KM independence assumption, and this cannot be detected from the times alone (Kaplan & Meier 1958, §3.2).
7. **Already on the board at run start (D4 b, #13):** kept as an "at least" duration; counts as lingering if that duration already exceeds τ; left out of the survival curve and the τ fit. Why: KM needs the start of each stay. *Note 24.11. (survival.md §8):* a track that restarts on the open board after a break (`appeared`) counts as an observed start (3,323 of 7,713 predicted arrivals), though many continue an earlier stay; D4 is therefore met only approximately, a named limitation.
8. **Output for the beekeeper (D6, #15):** per run and per 5-min window (= 10 clips): number of stays (traffic), number of lingering stays, share = lingering stays / all stays. A stay belongs to the window in which it starts. Dwell times are reported as distributions (KM curve; mean limited to a chosen time with the share still on the board at that time), not only as a mean (slide 42). Why 5 min: guards respond to induced robbing within 15 min (Couvillon et al. 2008), but only ~2 guards are present at a time, so shorter windows would be too sparse. *Note 24.11.:* with ~210–280 predicted arrivals per minute, 1-min windows would also have enough stays; 5 min is kept as a readability choice for the beekeeper, not a sample-size limit ([survival.md](../method/survival.md) §7).

(The Notion page also lists a D7, housekeeping only: research questions ticked, sources stored in the Notion library.)

## 5. Implications for our pipeline

- **ROI:** the border at the entrance slit decides whether half-inside guards count. A border on the board surface would split one stay into several short ones and bias the result towards "passing through", so the slit is included; a stay ends when the bee has fully gone into the hive; leaving through the image side ends it as censored.
- **Tracking (Phase 4):** for dwell time, identity errors matter more than detection errors, so the tracker metric should focus on association. *Update 18.11. (decision 79):* HOTA (Luiten et al. 2021), IDF1 and MOTA need ground truth in every frame and are not computable on our hand-clicked stays; tracking is scored on the stay interval (mostly tracked, fragmentation, start/end error) plus Level 3; a hybrid HOTA on V1 after the freeze is a diagnostic only ([evaluation plan](../method/evaluation_plan.md)). Fragmentations cut stays short and create extra stays; re-linking gap and distance are set here.
- **Survival analysis (Phase 5):** KM curve over stays with a known start; censored mixture fit, one vs. two processes; τ = $t_c$; sensitivity over a τ range; D5 run both ways.
- **Visualisation:** dwell times and shares shown as distributions (KM curves), not only means. The renderer is not covered by the Notion page; see `README.md` and decision #8 (v1 for debugging ID switches, v2 with dwell times, lingering highlight, "≥" for censored stays, share counter).
- **Beekeeper output:** share, count of lingering stays and traffic side by side, because the share depends on traffic: if foraging doubles, the share falls although the number of lingering bees stays the same.

## 6. Limitations and open points

- [S] **No source uses the share of lingering bees as a colony indicator.** It is our proposed proxy and goes into the Discussion as a limitation.
- [S] Defence, heat and resting all give the same signal (more bees staying): the share says *that* something changed, not *why*. This fits the scope rule.
- [S] Changes within minutes, like the defence reaction, could show up within our runs; longer trends cannot. With ~48 min of video we demonstrate the measurement, not a colony trend.
- [S] Only ~2 guards were present at a time (Couvillon et al. 2008), so per-window numbers can be small and noisy.
- [S] Some misassignment around τ is unavoidable (Sibly et al. 1990); the groups overlap at 10–60 s.
- [O] Phase 5: if the one-process model is not rejected, there is no separately detectable lingering group; then we report that result and the sensitivity range.
- [O] Phase 4: re-linking max gap and distance; tracker association metric; which hand-annotated clip checks D5.
- Closed 25.11.2026: guarding, fanning and defence occur in our clips (checked by David); shown on the Intro slide as motivation only, no classification (decision 90).
- **Tracking benchmark for the goal (22.11., primary sources checked):** the best published honey bee trackers reach their numbers only with a *trained* identity network, inside the hive (not on a landing board), with other metrics and windows. Bozek et al. 2021 (Nat Commun 12:1733, open copy https://pmc.ncbi.nlm.nih.gov/articles/PMC7979864/): "recovering ~79% of bee trajectories from five observation hives over 5 min timespans" (abstract, verbatim), with a CNN trained by a triplet loss; held-out / cross-validation figures (77 %, 70–86 %) not verified verbatim, so not cited. Bozek et al. 2018, "Pixel personality for dense object tracking in a 2D honeybee hive" (arXiv 1812.11797): mostly tracked 46 % over 5 min and 74 % / 71 % over 2 min (Table 1, MT = tracked >= 80 % of the life span), 10 fps, with an Inception-V3 classifier retrained on track fragments. Our goal of 75 % mostly tracked over 30 s (set by David 21.11.) lies in this range; it is a goal, not a value derived from the literature.

## 7. Sources

Core sources (full text read; PDFs kept in the Notion project files, not in Git):
- Sledevič, Serackis, Matuzevičius, Plonis & Vdoviak (2025). Visual recognition of honeybee behavior patterns at the hive entrance. *PLOS ONE* 20(2):e0318401. https://doi.org/10.1371/journal.pone.0318401 — closest prior work (YOLOv8 + tracking on the board); used for Q1–Q6, method, intro.
- Rodriguez, Chan, Alvarez Rios, Branson, Agosto-Rivera, Giray & Mégret (2022). Automated video monitoring of unmarked and marked honey bees at the hive entrance. *Front Comput Sci* 3:769338. https://doi.org/10.3389/fcomp.2021.769338 — Q2, Q5, method, intro.
- Nouvian, Reinhard & Giurfa (2016). The defensive response of the honeybee *Apis mellifera*. *J Exp Biol* 219:3505–3517. https://doi.org/10.1242/jeb.143016 — Q1, Q2, Q6, intro. Note: cites Butler & Free as "1951" in the text but lists only 1952.
- Moore, Breed & Moor (1987). The guard honey bee: ontogeny and behavioural variability of workers performing a specialized task. *Anim Behav* 35:1159–1167. https://doi.org/10.1016/S0003-3472(87)80172-0 — Q1, Q2, Q4, Q5, Q6.
- Couvillon, Robinson, Atkinson, Child, Dent & Ratnieks (2008). En garde: rapid shifts in honeybee, *Apis mellifera*, guarding behaviour are triggered by onslaught of conspecific intruders. *Anim Behav* 76:1653–1658. https://doi.org/10.1016/j.anbehav.2008.08.002 — Q1, Q6, intro.
- Sibly, Nott & Fletcher (1990). Splitting behaviour into bouts. *Anim Behav* 39:63–69. https://doi.org/10.1016/S0003-3472(05)80726-2 — Q3, intro.
- Kaplan & Meier (1958). Nonparametric estimation from incomplete observations. *J Am Stat Assoc* 53(282):457–481. https://www.jstor.org/stable/2281868 — method, intro.

Methods sources, bibliographic data checked 23.11. (Crossref), abstract only (full text not accessible): Slater, P.J.B. & Lester, N.P. (1982). Minimising errors in splitting behaviour into bouts. *Behaviour* 79(2–4):153–161. https://doi.org/10.1163/156853982X00229 — the criterion formula is derived and checked numerically in `src/tuersteher/survival.py` (identical to the bout-ending criterion of diveMove). Langton, S.D., Collett, D. & Sibly, R.M. (1995). Splitting behaviour into bouts; a maximum likelihood approach. *Behaviour* 132(9–10):781–799. https://doi.org/10.1163/156853995X00144. McLachlan, G.J. (1987). On bootstrapping the likelihood ratio test statistic for the number of components in a normal mixture. *Applied Statistics* 36(3):318–324. https://doi.org/10.2307/2347790. Efron, B. (1981). Censored data and the bootstrap. *J Am Stat Assoc* 76(374):312–319. https://doi.org/10.1080/01621459.1981.10477650. Kalbfleisch, J.D. & Prentice, R.L. (1980). *The Statistical Analysis of Failure Time Data.* Wiley (log(−log) interval for S(t)).

Cited only through another source (not read): Butler & Free (1952), *Behaviour* 4:262–292, the classic primary source on entrance behaviour, via Nouvian et al. (2016) and Moore et al. (1987); **not obtainable**.

Only if a decision needs them (not cited above):
- Huang & Qin (2012). *J Am Stat Assoc* 107(499):946–957, https://pmc.ncbi.nlm.nih.gov/articles/PMC3758493 — length bias of stays already running at the start of observation. Not needed after D4.
- Luiten et al. (2021). HOTA. *Int J Comput Vis* 129:548–578, https://doi.org/10.1007/s11263-020-01375-2 — cited for why HOTA is not computable here (needs per-frame GT, decision 79) and for the hybrid diagnostic.
- EU Reference Laboratory for honeybee health, chronic paralysis form, https://minagric.gr/images/stories/en_docs/livestock/bee_health/CHRONIC_PARALYSIS.pdf — only as a disease example for the beekeeper motivation (a flight board occupied by sick bees).
