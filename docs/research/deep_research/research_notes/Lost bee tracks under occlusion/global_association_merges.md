# Global / offline association through merges, splits and full occlusion

Research notes, 26.11.2026. The problem: a fixed top-down camera, 59.94 fps, ~90 bees at ~40 px each, YOLO26s-seg masks, ByteTrack plus end-to-start min-cost stitching. 73 % of track deaths happen because one bee covers another and the hidden bee has no detection. 27 % of bee-frames are ID switches. Perfect stitching of today's pieces is capped at 31–50 % "mostly tracked" (MT).

Tags used below:
- **[verified]**: read in the primary text during this session.
- **[abstract/secondary]**: only the abstract, the docs or a secondary page was read.
- **[unverified]**: from background knowledge, with no primary text read in this session; check before citing on a slide.

---

## Q1 Conservation and flow tracking with merge (undersegmentation) events: which methods represent "two objects in one detection" or "an object hidden for k frames", and how much did it help?

### Takeaway
Two families model our failure directly:
- **Conservation tracking** (Schiegg et al. 2013; used in ilastik) gives each detection an integer object count (0, 1, 2, …, m) and enforces "objects in = objects out" at every detection. A bee hidden under a neighbour becomes "the neighbour's mask carries 2 bees".
- **Zhang/Li/Nevatia's Explicit Occlusion Model** (2008) adds "hidden object" hypotheses at the occluder's position. Such a hypothesis may only be used if the occluder's own detection is used.

Both report clear gains in coverage and recovered mergers. Zhang's EOM also **doubled ID switches** on CAVIAR (7 → 15). Filling the occlusion gap does not by itself fix the identity at the split. Ben Shitrit's multi-commodity flow, lifted multicut and MPNTrack do not model "two in one detection". They depend on appearance, and appearance is what failed for us.

### Cited Findings
**Conservation tracking (Schiegg, Hanslovsky, Kausler, Hufnagel, Hamprecht, ICCV 2013)**
- Mechanism [verified]: a factor graph in which each detection X_i^t has a random variable for the *number of objects it contains*. Transition variables T_ij^t carry integer object counts between detections in adjacent frames. Conservation laws require the count in a detection to equal the sum of incoming counts and the sum of outgoing counts, with divisions accounted for. Appearance and disappearance have their own weights (w_app, w_van). Inference is an ILP solved with CPLEX, in C++. — [Schiegg et al. ICCV 2013 PDF](https://openaccess.thecvf.com/content_iccv_2013/papers/Schiegg_Conservation_Tracking_2013_ICCV_paper.pdf)
- Identity through mergers [verified]: once a detection is known to contain k objects, a spatial Gaussian mixture with k components is fitted to its pixels. Post-hoc linking then "yields identity preservation for temporarily merged targets … even for objects which are merged during longer sequences". — [Schiegg et al. 2013](https://openaccess.thecvf.com/content_iccv_2013/papers/Schiegg_Conservation_Tracking_2013_ICCV_paper.pdf)
- Results [verified]:
  - Dataset B (dense Drosophila 3D+t, ~800 cells, 100 time steps, m = 4 objects per detection allowed; ground truth has 1,878 mergers and 1,466 resolved-merger events): the model finds the true number of targets in multi-object detections with precision 0.78, and resolves merged objects to their original identities with f-measure 0.68. Division f-measure is 0.71, against 0.06 for the competing model [5].
  - Dataset C (Mitocheck 2D+t): merger f-measure 0.76 with global conservation, against 0.49 for the local merger classifier alone. Over 720 parameter configurations the merger f-measure has a standard deviation of only 0.08 (0.02 for divisions).
  - Dataset A (sparser): overall f-measure 0.94 vs 0.96 for the prior model.

  — [Schiegg et al. 2013](https://openaccess.thecvf.com/content_iccv_2013/papers/Schiegg_Conservation_Tracking_2013_ICCV_paper.pdf)
- ilastik implementation [abstract/secondary]:
  - An "Object Count" classifier labels each detection as false detection / 1 object / 2 objects / …. "Max. Object per Merger" sets the largest count.
  - "Appearance cost" and "Disappearance cost" penalise tracks that start or end away from the field-of-view border. A value of ≥ 1000 effectively forbids this. "Border width" defines the border.
  - Solver: "Flow-based" (open source, described as much faster) or ILP (needs a commercial solver). "Frames per split" breaks long videos into pieces.
  - The page says it "can resolve merges of reasonable size". It gives no accuracy numbers.

  — [ilastik tracking documentation](https://www.ilastik.org/documentation/tracking/tracking)
- The flow-based solver goes back to Haubold et al. (ECCV 2016, a generalised successive-shortest-paths solver for conservation tracking with divisions) [unverified, paper not read]. — [Haubold et al. ECCV 2016 (Springer)](https://link.springer.com/chapter/10.1007/978-3-319-46478-7_35)

**Explicit Occlusion Model (Zhang, Li, Nevatia, CVPR 2008)**
- Mechanism [verified]:
  - Data association is MAP min-cost flow over the whole sequence. Observation x_i is "directly occludable" by x_j if their distance and scale ratio are below thresholds.
  - An occluded-object hypothesis x̃_i^j takes the *position and time of the occluder x_j* and the *size and appearance of the occludee x_i*. It has no observation likelihood.
  - The constraint f̃_ij ≤ f_j means a hidden hypothesis can be used only if the occluder is used.
  - The solver is iterative: solve the flow, fix the chosen observations, add occluded hypotheses behind them, solve again, until convergence. Similar hypotheses are merged by mean-shift.

  — [Zhang, Li, Nevatia 2008 PDF](https://www.cvlibs.net/projects/autonomous_vision_survey/literature/Zhang2008CVPR.pdf)
- Results on CAVIAR, 140 GT trajectories [verified]. Columns are Wu et al. → Algorithm 1 (flow, no EOM) → Algorithm 2 (with EOM):

  | Metric | Wu et al. | Alg. 1 | Alg. 2 (EOM) |
  |---|---|---|---|
  | MT | 106 | 104 | 120 |
  | PT | 25 | 29 | 15 |
  | ML | 9 | 7 | 5 |
  | Fragments | 35 | 58 | 20 |
  | ID switches | 17 | 7 | 15 |

  EOM cut fragments by about 3× and raised MT, but **ID switches went from 7 to 15**. The authors note the full-occlusion gain in detection rate is small because CAVIAR has few fully occluded people. — [Zhang et al. 2008](https://www.cvlibs.net/projects/autonomous_vision_survey/literature/Zhang2008CVPR.pdf)
- Speed [verified]: 7,000 observations over 3,500 frames solved in 30 s. EOM added 11,000 occluded hypotheses and solved in about 2 min (3.7 GHz PC, 2008). — [Zhang et al. 2008](https://www.cvlibs.net/projects/autonomous_vision_survey/literature/Zhang2008CVPR.pdf)
- A Python min-cost-flow MOT implementation following Zhang 2008 exists (py-globalflow) [abstract/secondary, code not inspected]. — [cheind/py-globalflow](https://github.com/cheind/py-globalflow)

**Multi-commodity network flow (Ben Shitrit, Berclaz, Fleuret, Fua, TPAMI 2014)**
- Mechanism [verified]:
  - Trajectories are flows on a DAG over a ground-plane grid. Each identity, or identity group, is a separate commodity that may not mix.
  - Appearance or "soft biometric" cues assign flows to identities, and they help "even when those cues appear only at distant time intervals".
  - The method is an ILP relaxed to an LP. K-shortest paths (single commodity) runs first to prune the graph, and unambiguous chains are grouped into tracklets so it can run in real time.

  — [Ben Shitrit et al. TPAMI preprint](https://infoscience.epfl.ch/record/181551/files/top_1.pdf?version=1)
- The paper claims better identity preservation than the state of the art on APIDIS, ISSIA, PETS'09 and full basketball matches [abstract/secondary; numbers not extracted]. — [EPFL Infoscience record](https://infoscience.epfl.ch/record/181551)

**Lifted multicut (Tang et al. CVPR 2017) and MPNTrack (Brasó & Leal-Taixé CVPR 2020)** [unverified, papers not read this session]
- Both are graph-partitioning and learned-edge formulations. Lifted edges add long-range "same/different person" terms from a person re-identification net. MPNTrack learns edge costs with a message-passing network over a min-cost-flow graph.
- Neither has a variable for "this detection contains two people". Occlusion is handled only by allowing edges that skip frames, and their gains come from strong pedestrian re-ID features. — [Tang et al. CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Tang_Multiple_People_Tracking_CVPR_2017_paper.html); [Brasó & Leal-Taixé, arXiv 1912.07515](https://arxiv.org/abs/1912.07515)

### Inferences
- **Our failure has the same shape as conservation tracking's "merger".** In a top-down view the occluder's mask covers the hidden bee, so the hidden bee is inside a detection, not missing from the scene. Conservation tracking forces every mid-board track end to be absorbed somewhere. With appearance and disappearance costs high away from the slit, edge and border, the cheapest absorber is a neighbour whose count rises to 2. Every mid-board start must then be emitted by a count-2 neighbour.
- **This differs from what was already tried.** "Hidden-bee witness" linking and contact cuts were local or heuristic. Conservation tracking puts the counts into *one global optimisation over all frames*, so a neighbour can only carry and release as many bees as it absorbed. Count consistency then rules out many wrong links at once.
- **Zhang's IDS increase is a warning.** Placing a hidden bee at the occluder's position keeps the track alive (better MT and stay censoring) but does not decide *which* bee emerges. Expect coverage and stay continuity to improve more than ID switches.
- Ben Shitrit, lifted multicut and MPNTrack all depend on distinctive appearance. The triplet identity CNN and the identity-net relinking already failed on our unmarked, look-alike bees, so these are low priority.

### Gaps
- The ilastik / Haubold flow solver's merger accuracy and speed on dense 2D+t animal data with ~90 objects and ~1,800 frames per 30-s clip: no published number found.
- How GMM de-merging (built for round, slow cells) behaves for elongated, fast-moving bees: not reported.

---

## Q2 Multiple hypothesis tracking (MHT): does deferring ambiguous decisions help in crowds?

### Takeaway
MHT-DAM (Kim et al. ICCV 2015) beat the best published MOT15 method by more than 7 MOTA points and roughly doubled MT (16.0 % vs 8.5 %). The authors attribute most of the gain to *online appearance models per hypothesis*. Motion-only MHT needed a long look-ahead (N-scan) to work. For unmarked bees, where appearance does not separate individuals, the evidence that deferral alone helps is weak.

### Cited Findings
- Mechanism [verified]:
  - Track trees hold alternative association hypotheses. The best global hypothesis is the maximum weighted independent set.
  - N-scan pruning (N = 5 in all experiments) keeps decisions open for N frames, and branches are capped at B_th.
  - The score combines motion (Kalman) and an online appearance regressor (multi-output regularised least squares on CNN features reduced by PCA to 256 dimensions).

  — [Kim et al. ICCV 2015 PDF](https://openaccess.thecvf.com/content_iccv_2015/papers/Kim_Multiple_Hypothesis_Tracking_ICCV_2015_paper.pdf)
- Results [verified]:
  - MOT challenge (2015): MHT-DAM outperformed the best previously published method by more than 7 % MOTA, with 16.0 % MT against 8.5 % for the next competitor and "the lowest number of ID switches by a large margin".
  - Motion-only MHT "is negatively affected when the N-scan parameter is small", while appearance makes it insensitive. "Appearance modeling is particularly helpful in preventing identity switches."
  - On PETS, basic motion-only MHT was "better or comparable" to a leading global method.

  — [Kim et al. 2015](https://openaccess.thecvf.com/content_iccv_2015/papers/Kim_Multiple_Hypothesis_Tracking_ICCV_2015_paper.pdf)
- Origin: Reid 1979 (IEEE Trans. Automatic Control) [unverified, not read].

### Inferences
- What MHT adds over our two-round ByteTrack is that it keeps "A continues / B continues" alternatives alive through a contact. At 60 fps a 2–3 s occlusion is 120–180 frames, which is far beyond any practical N-scan window. The disambiguating evidence for a bee comes after the occlusion and is mostly motion. MHT therefore offers little that a global offline graph (Q1) does not already give, at much higher implementation cost.
- MHT is low priority. Its reported gains rest on appearance, the same signal that failed in our DeepSORT/BoT-SORT-style veto.

### Gaps
- No MHT result found on dense animal datasets with near-identical individuals.

---

## Q3 Multi-animal tracking systems that handle crossings and occlusion explicitly: what do they do when an individual is fully hidden, and how accurate are they?

### Takeaway
The closest match is **anTraX** (Gal, Saragosti, Kronauer, eLife 2020). It never splits merged blobs. Instead:
1. It closes all tracklets at any many-to-one or one-to-many link, so every tracklet is pure.
2. It builds a DAG of single-ant and multi-ant tracklets.
3. It propagates identities over the graph using conservation rules and a "twin-node" topological rule.

On its benchmarks this raised the share of ant-frames assigned to an identity from 0.07–0.89 to 0.48–0.997 at equal or lower error. It needs a few confident identity sources (colour tags plus a CNN). For unmarked animals the topology alone resolves only unambiguous events.

idtracker.ai and TRex also detect crossings and assign identity only outside them. Both need distinguishable individuals. Ctrax splits merged blobs by expected area.

The only dense *unmarked honeybee* result found (Bozek et al.) reconstructed about 46 % of trajectories over 5 min. That is a realistic ceiling for our setting.

### Cited Findings
**anTraX (Gal et al. eLife 2020)**
- Tracklet construction [verified]:
  - A blob linked exclusively to one blob continues its tracklet.
  - "Whenever a blob in the current or previous frames is connected to more than one blob, the tracklets of the linked blobs in the previous frames will 'close', and new tracklets will 'open'". The link becomes an edge in a directed acyclic tracklet graph.
  - Multi-ant tracklets are their own nodes. Blobs are linked by optical flow, run only where there is more than one linking option, because it was "significantly more accurate than … simple overlap or linear assignment".

  — [anTraX eLife PDF](https://cdn.elifesciences.org/articles/58145/elife-58145-v1.pdf)
- Propagation rules [verified]. Each node keeps a list of *possible* IDs and a list of *assigned* IDs.
  - **Horizontal negative:** an assigned ID is removed from every time-overlapping node, because an ant is in one place only.
  - **Vertical positive:** if exactly one parent or child can carry the ID, it is assigned there.
  - **Vertical negative:** an ID that no child or parent can carry is removed.
  - **Topological "twin nodes":** a pair of nodes forming a 2-vertex cut whose enclosed subgraph has no sources or sinks must have identical composition. So whatever enters a merge cluster must exit it.
  - Only non-ambiguous propagation is done, and it halts on any contradiction. It is greedy and ranked by classifier confidence. Formal Bayesian inference (Nillius et al. 2006) is named but not used.

  — [anTraX eLife PDF, main text and Appendix §3](https://cdn.elifesciences.org/articles/58145/elife-58145-v1.pdf)
- Open boundaries [verified]: tracklets that touch a user-marked entry/exit boundary are cut off and "do not participate in the propagation process" (they are neither sources nor receivers), because they can gain or lose animals. — [anTraX PDF, Appendix §3.4](https://cdn.elifesciences.org/articles/58145/elife-58145-v1.pdf)
- Results [verified]. Table 2, assignment rate and error without → with graph propagation (error estimated from 500 human-judged samples, Clopper–Pearson 95 % CI):

  | Dataset | Assignment rate | Assignment error |
  |---|---|---|
  | J16 | 0.28 → 0.93 | 0.012 → 0 |
  | A36 | 0.24 → 0.81 | 0.014 → 0.006 |
  | C32 | 0.26 → 0.79 | 0.042 → 0.022 |
  | G6×16 | 0.57 → 0.89 | 0.122 → 0.078 |
  | V25 (open boundary) | 0.07 → 0.48 | 0.058 → 0.012 |
  | T10 | 0.56 → 0.96 | 0.06 → 0.018 |
  | D16 | 0.89 → 0.997 | 0.004 → 0 |

  "Assignments made by the propagation algorithm are as reliable as the assignments made directly by the classifier", and propagation "successfully blocks" classifier errors. — [anTraX eLife PDF](https://cdn.elifesciences.org/articles/58145/elife-58145-v1.pdf)
- Positions [verified]: IDs are also assigned to multi-animal blobs, which "provides an approximate location for analysis, even when an animal cannot be individually segmented". — [anTraX PDF](https://cdn.elifesciences.org/articles/58145/elife-58145-v1.pdf)
- Requirements [verified]: "successful propagation … requires at least one identification of each ID". The classifier in the paper works on colour tags. Group sizes in the benchmarks are 10–36 ants. — [anTraX PDF](https://cdn.elifesciences.org/articles/58145/elife-58145-v1.pdf)

**idtracker.ai (Romero-Ferrero et al. 2019)** [abstract/secondary]
- One CNN classifies each blob as a single animal or a crossing. Fragments of single-animal images train a second identification CNN.
- Reported identification accuracy: about 99.96 % for 60 zebrafish, about 99.99 % for 100 zebrafish, 99.997 % for up to 72 flies and > 99.5 % for 80–100 flies.
- A 2025 follow-up notes that accuracy "gradually declines" in harder videos.
- How identities are carried through crossings (interpolation after tracking) was not verified this session.

— [bioRxiv 280735](https://www.biorxiv.org/content/10.1101/280735v1.full-text); [eLife reviewed preprint 107602](https://elifesciences.org/reviewed-preprints/107602v1.pdf)

**TRex (Walter & Couzin, eLife 2021)** [unverified, not read]: visual identification trained on segments where all individuals are separated. Like idtracker.ai, it depends on individuals looking different. — [TRex eLife 2021](https://elifesciences.org/articles/64000)

**Ctrax (Branson et al. Nat Methods 2009)** [abstract/secondary]: each connected foreground component is first taken as one fly. Components that differ strongly from the average fly in size or aspect ratio are merged, split or discarded. The expected fly size also decides "how many flies a large component probably contains". Users report that close flies still merge into one ellipse. — [Ctrax install page](https://ctrax.sourceforge.net/install.html); [Ctrax user group thread](https://groups.google.com/g/ctrax/c/9h0pwImvBZA)

**DeepLabCut multi-animal (Lauer et al. Nat Methods 2022)** [abstract/secondary]: local tracking, then global tracklet stitching cast as network-flow optimisation. Edge costs use spatial, motion and "dynamic similarity" cues, and optional identity prediction "further reduces identity switches". The benchmarks are 3 mice, parenting mice, marmoset pairs and 14 fish. Numbers were not extracted because the PMC page was blocked. — [DLC multi-animal user guide](https://deeplabcut.github.io/DeepLabCut/docs/maDLC_UserGuide.html); [bioRxiv 2021.04.30.442096](https://www.biorxiv.org/content/10.1101/2021.04.30.442096v1.full-text)

**Unmarked dense honeybees (Bozek et al.)**
- CVPR 2018 [abstract/secondary]: U-Net detection plus a recurrent step finds 96 % of bees, with location error about 7 % of body length and 12° orientation error. The dataset has 375,000 labelled bee instances in 720 frames. — [Bozek et al. CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Bozek_Towards_Dense_Object_CVPR_2018_paper.pdf)
- arXiv 1812.11797, "Pixel personality" [abstract/secondary]:
  - Short segments come from matching class, position and orientation. They are linked by an appearance model trained adaptively per video.
  - About 46 % of trajectories were reconstructed in 5-min recordings, and over 71 % were reconstructed for at least 2 min. The data are 876 unmarked bees over 3,000 frames in two colonies of about 10³ bees.

  — [Bozek et al. arXiv 1812.11797](https://arxiv.org/abs/1812.11797)

### Inferences
- **The anTraX structure fits our board directly.**
  - Our "objects only enter or leave at the slit, front edge, image border or by landing/take-off" is anTraX's closed ROI with marked open boundaries.
  - A mid-board end with no take-off is a merge into a neighbour node. A mid-board start with no landing is a split from one.
  - The twin-node rule decides identity *without appearance* in the 1-in/1-out case. If bee A goes under C, and later exactly one bee emerges from C with no other merge into C in between, the emerging bee is A for certain.
- **Our failed "witness" linking was a local, greedy version of this rule.** The differences that could matter:
  - (a) anTraX first cuts every tracklet at every multi-link, so the graph's pieces are pure. Our pieces already mix bees (31–50 % ceiling).
  - (b) anTraX propagates only unambiguous assignments and abstains otherwise.
  - (c) The horizontal exclusion rule stops one bee from being in two places at once.
- **The hard limit is unmarked bees.** In 2-in/2-out events, two bees go under or touch, then two emerge. Topology says *which pair* emerges but not *which is which*. anTraX resolves this with colour-tag classifiers we don't have. Bozek's 46 % on unmarked bees shows that even appearance learning only partly solves it.
- **For our objective (stay duration), an unresolved 2-in/2-out event need not be guessed.** It can be carried as two hypotheses. Swapping identities at time t preserves the *sum* of the two durations but changes the individual durations. Each affected stay therefore gets an interval: the shorter and longer of the two possible pairings. That interval can be treated like interval censoring in the Kaplan–Meier / τ analysis (needs checking in docs/method/survival.md).

### Gaps
- The share of our occlusion episodes that are 1-in/1-out (resolvable by topology alone) versus k-in/k-out (ambiguous) is unknown. It can be measured on the 255 hand-followed train bees and the 167 val stays before building anything. It decides the expected gain.
- No numbers found for idtracker.ai or TRex on animals that are fully hidden (not merely touching) for seconds.
- DLC multi-animal stitching numbers were not read (PMC blocked automated access).

---

## Q4 Track-and-reconstruct / trajectory imputation through occlusion, and merge/split links in the stitching step

### Takeaway
The cheapest method we have not tried is the **u-track gap-closing LAP with merge and split links** (Jaqaman et al. Nat Methods 2008). It extends our end-to-start min-cost assignment with *end-to-middle* (merge into a still-running track) and *start-to-middle* (split from a running track) candidates, all in one global linear assignment. A maintained Python implementation, **LapTrack**, supports this. Interpolation (GSI in StrongSORT) and Luiten's reconstruction fill paths but do not decide identity.

### Cited Findings
- **u-track** [abstract/secondary]:
  - Step 1 links particles frame to frame. Step 2 links track segments.
  - Both steps are globally optimal LAPs. Step 2 has three link types: end-to-start (gap closing, "temporary disappearance"), end-to-middle ("merging") and start-to-middle ("splitting"), with costs g_IJ, m_IJ and s_IJ in one cost matrix.
  - The costs are squared distance plus, for merges and splits, an intensity term. Merge and split costs compare the intensity after merging with the sum of the parts, which is a conservation cue.

  — [Jaqaman et al. 2008, DOI](https://www.doi.org/10.1038/NMETH.1237); [TrackMate LAP trackers docs](https://imagej.net/plugins/trackmate/trackers/lap-trackers); [u-track GitHub](https://github.com/DanuserLab/u-track); [u-track 2.1.2 documentation](https://downloads.openmicroscopy.org/u-track/2.1.2/artifacts/u-track-2.1.2.pdf)
- **LapTrack** (Fukai & Kawaguchi, Bioinformatics 2023): a Python reimplementation of TrackMate/u-track-style LAP tracking with gap closing, merging and splitting. TrackMate and LapTrack simplify some of the original u-track cost terms [abstract/secondary]. — [LapTrack, Bioinformatics 39(1) btac799](https://academic.oup.com/bioinformatics/article/39/1/btac799/6887138)
- **StrongSORT GSI** (Gaussian-smoothed interpolation) and **AFLink** [unverified, not read]: GSI fills gaps in already-linked tracks by Gaussian-process regression. It improves recall and MOTA a little but does not change identity. AFLink (appearance-free link) was already tried in our identity-aware form. — [Du et al. arXiv 2202.13514](https://arxiv.org/abs/2202.13514)
- **Luiten, Fischer, Leibe, "Track to Reconstruct and Reconstruct to Track"** (RA-L 2020) [unverified, not read]: reconstructs objects in 3D from stereo and video and uses the reconstruction to re-associate after long occlusions. It needs depth or 3D structure, which our single fixed top-down camera does not provide. — [arXiv 1910.00130](https://arxiv.org/abs/1910.00130)
- Zhang 2008 (Q1) is the flow-based version of imputation: occluded hypotheses sit at the occluder's position. This fills gaps (fragments 58 → 20) but raised ID switches (7 → 15) on CAVIAR [verified]. — [Zhang et al. 2008](https://www.cvlibs.net/projects/autonomous_vision_survey/literature/Zhang2008CVPR.pdf)

### Inferences
- **u-track merge and split links act on the stitching step we already have.** They add a "this end goes under that running track" option, so a dying hidden bee no longer has to be linked to *some* start within 1 s and 20 px. That forced choice is where wrong stitches can come from. With a merge cost (distance to the neighbour's mask plus a mask-area increase) and a split cost, the solver decides globally which neighbour carried the bee.
- Chaining merge(A → C at t1) with split(C → B at t2) gives the A–B link with conservation bookkeeping, which is the formal version of the "witness" idea. This only helps if the rest of the global assignment adds constraints the witness heuristic lacked: each carrier releases at most as many bees as it absorbed, and the costs compete across the whole clip. That is an untested hypothesis.
- **Physics prior for the hidden path.** During the hidden interval the bee's position is the carrier's mask centroid, or a point inside the carrier's mask, as in anTraX and Zhang. That is enough for an on-board / off-board ROI decision and therefore for dwell time, even if the exact path is unknown.

### Gaps
- No published number for u-track merge/split linking on dense animals that look alike. Its validations are on fluorescence particles.
- Whether LapTrack's merge/split cost API takes custom per-pair costs (mask overlap, area change) was not checked in its docs.

---

## Q5 Which approach best fits our structure, and is it feasible in about 3 days?

### Takeaway
**Recommended: a conservation / tracklet-graph pass in the style of anTraX, with count variables from conservation tracking, run over today's detection cache.**
1. Cut tracks at every contact so the pieces are pure.
2. Allow appearance and disappearance only at the slit, front edge and border, or with a landing/take-off cue.
3. Force every other end or start to be a merge into, or a split from, a neighbour whose count goes 1 → 2 → 1.
4. Propagate identity only where unambiguous: 1-in/1-out through the twin-node rule, plus motion and heading for 2-in/2-out events.
5. Report the rest as bounded stay intervals.

The cheapest first test is u-track-style merge/split links in the existing min-cost stitching, through LapTrack or our own cost matrix (1 day). The full ILP conservation model with an open-source solver is next (2–3 days). Do not expect ID-switch gains from imputation alone (Zhang: IDS ×2).

### Cited Findings
- Entry/exit at known places only, encoded as costs: ilastik's appearance and disappearance costs (≥ 1000 forbids them away from the border) and "Border width". — [ilastik docs](https://www.ilastik.org/documentation/tracking/tracking)
- Open-boundary handling: cut tracklets at the boundary and exclude them from propagation. — [anTraX PDF, Appendix §3.4](https://cdn.elifesciences.org/articles/58145/elife-58145-v1.pdf)
- Global conservation lifts merger detection well above local classifiers (f 0.76 vs 0.49) and is robust to parameters (SD 0.08 over 720 settings). — [Schiegg et al. 2013](https://openaccess.thecvf.com/content_iccv_2013/papers/Schiegg_Conservation_Tracking_2013_ICCV_paper.pdf)
- Propagating only unambiguous assignments gives errors as low as the confident sources and blocks classifier errors. — [anTraX PDF](https://cdn.elifesciences.org/articles/58145/elife-58145-v1.pdf)
- Imputing hidden objects fills gaps but can raise ID switches. — [Zhang et al. 2008](https://www.cvlibs.net/projects/autonomous_vision_survey/literature/Zhang2008CVPR.pdf)
- Realistic ceiling for unmarked dense bees: about 46 % of trajectories over 5 min. — [Bozek et al. arXiv 1812.11797](https://arxiv.org/abs/1812.11797)

### Candidate table (mechanism · reported gain · data needs · effort · why it could work where earlier attempts failed)

| # | Candidate | Mechanism | Reported gain (dataset, metric) | Data needs | Effort (Mac M4 Pro) | Why it might beat what was tried |
|---|---|---|---|---|---|---|
| A | u-track merge/split LAP stitching (LapTrack or own cost matrix) | End-to-start, end-to-middle and start-to-middle links in one global LAP; merge cost = distance to carrier plus mask-area increase | No dense-animal number found; widely used for particles [abstract/secondary] | None new; tune on V1 val, check on train clicks | ~1 day; LapTrack is pip-installable (unverified for custom costs) | Today's stitching must give every hidden bee's end *some* start. Merge links let it "park" under a neighbour, which removes forced wrong stitches |
| B | anTraX-style pure-tracklet graph + conservation propagation (twin nodes, exclusion, open boundaries) | Cut at every multi-link (mask overlap or contact); single- and multi-bee nodes; propagate IDs only when unambiguous | Assignment rate 0.07–0.89 → 0.48–0.997 at equal or lower error, ants with colour tags (eLife 2020 Table 2) [verified] | Identity "sources" = confident single-bee tracklets; slit, edge and border polygons (ROI exists) | 2–3 days in Python (networkx); greedy rules, no solver | Global and abstaining. Pieces are pure before linking, which removes the 31–50 % ceiling caused by mixed pieces. Topology resolves 1-in/1-out hidden events without appearance |
| C | Conservation tracking with object counts (Schiegg/ilastik) | Integer count per mask (0–m); in = out per detection; appearance/disappearance only at boundaries; ILP or flow solver | Merger f 0.76 vs 0.49 local; resolved-merger f 0.68; count precision 0.78 (cells) [verified] | A count classifier "1 vs 2 bees in this mask": derive labels where a clicked train bee has no own detection (≤ 1 h checking) | 2–3 days with OR-Tools/HiGHS (open source); or try ilastik Animal Tracking with the masks exported as label images (unverified that YOLO masks import cleanly) | Makes "hidden under neighbour" a first-class state; global count consistency limits impossible merges |
| D | Zhang EOM (occluded hypotheses at the occluder) in min-cost flow | Add hidden-bee nodes at the occluder position, usable only if the occluder is used; iterative flow | CAVIAR: MT 104 → 120, fragments 58 → 20, **IDS 7 → 15** [verified] | None new | ~2 days (py-globalflow as a base, unverified) | Keeps stays alive through occlusion (fewer false "lost" censorings), but may hurt identity; good for dwell time, not for ID switches |
| E | MHT (Kim 2015) | Deferred decisions with N-scan | MOT15: +7 MOTA, MT 16.0 vs 8.5 %, gains credited to appearance [verified] | Appearance model (failed for us) | 3+ days | Unlikely: occlusions last 100+ frames, longer than any N-scan window; appearance is weak |
| F | Ben Shitrit MCNF, lifted multicut, MPNTrack | Identity commodities / learned long-range edges | Claimed better identity preservation on pedestrians and sports [abstract/secondary, unverified] | Strong re-ID or soft biometrics | 3+ days | Unlikely: relies on appearance, which failed for us |

### Inferences
- **Candidate B (+C counts) fits the structure best.** Bees cannot vanish mid-board, so every mid-board end is a merge and every mid-board start is a split. This turns the 73 % occlusion deaths into graph edges instead of losses.
- **Dwell time does not need perfect identity.** On-board status during a hidden interval is inherited from the carrier, which is also on the board. For 2-in/2-out ambiguities, the duration is bounded by the two pairings, so the share of lingering bees can be reported as a range. This keeps "measure how long" honest without a classifier. It matches lecture rule S.27: predictions come with uncertainty.
- **Step zero, a few hours on existing data:** use the hand-clicked train bees to count occlusion episodes by type (1-in/1-out vs k-in/k-out, duration, carrier identifiable). If most are 1-in/1-out, B is likely to give a clear gain. If most are crowded k-in/k-out, the realistic outcome is bounded stays (Bozek-level ceiling), not higher MT.
- Validate only on 2123 val (V1 and the 167 clicked stays). 2125 and the test set stay untouched, per AGENTS.md.

### Gaps
- No primary source reports merge-aware global association on *unmarked*, *near-identical* insects at ~90 individuals and 60 fps. All gain estimates above are transfers from cells, tagged ants or pedestrians.
- Whether YOLO26s-seg gives the occluder's mask the area increase that a count classifier could use, or masks only the top bee's outline, is unknown. Check on train frames before choosing C over B.
- Landings and take-offs are mid-board sources and sinks that break strict conservation. A cue is needed to tell them apart from occlusions (speed or blur at first or last detection, or no carrier nearby). Not covered by any source found.
