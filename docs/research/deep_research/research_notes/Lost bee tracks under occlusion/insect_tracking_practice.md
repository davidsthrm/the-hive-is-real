# How insect-tracking practice handles lost tracks, occlusion and hive-entrance events

Scope: published honeybee and social-insect tracking systems. Covers (a) keeping identities in dense groups, (b) detecting entrance/exit events, (c) dwell or residence time from broken tracks. Our setup for comparison: top-down landing board, 59.94 fps, about 40 px bees, about 90 bees at once, YOLO26s-seg + ByteTrack + offline stitching. 44 % of val bees are mostly tracked (≥ 80 % of the stay), 30–36 % on test. The KM share moves from 0.33 to 0.97 depending on how a lost track at the slit is typed; the truth is 0.63.

Verification level: **[full text]** means numbers were read in the paper. **[abstract/search]** means they come only from an abstract, index record or search snippet, so check them before quoting on a slide. **[preprint]** means not peer reviewed.

## Hive-entrance tracking: how entrance/exit events are classified, how tracks lost at the entrance are handled, and what accuracy is reached

### Takeaway
Every entrance system we found classifies events from **where a track starts and ends relative to zones or a box**. None re-identifies a bee after it is lost. Tracks that cannot be typed are **dropped as "noise"**, not forced into "entered" or "censored". Departures (bees leaving the hive) are consistently harder than arrivals. All of them work at much lower density than our ~90 bees: 8–30 bees in Rodriguez et al. 2022. So nothing published gives a ready rule for "lost in a crowd at the slit".

### Cited Findings
**Rodriguez et al. 2022, "Automated Video Monitoring of Unmarked and Marked Honey Bees at the Hive Entrance", Front. Comput. Sci. 3:769338 [full text]**
- Setup: 4 MP IP camera, 2560 × 1440 at 20 fps, resized to 640 × 360 for processing, natural light. An acrylic cover keeps bees in the focal plane of the ramp. The ramp holds 8–30 bees. Bee size in pixels is not stated; tags are about 25 × 25 px. — [Rodriguez et al. 2022](https://www.frontiersin.org/articles/10.3389/fcomp.2021.769338/full)
- Detection: multi-animal pose estimation (Part Affinity Fields, VGG-19 front end) with 5 keypoints. Keypoint mAP: thorax 98.7 %, head 99.1 %, abdomen tip 95.0 %, antennae 90.4–94.4 %. YOLOv3 on thorax reached 79.8 %, against 97.6 % for a thorax-only keypoint model. Validation: 30 % of 270 frames with 1,452 labelled bees. — [Rodriguez et al. 2022](https://www.frontiersin.org/articles/10.3389/fcomp.2021.769338/full)
- Tracking: frame-to-frame Hungarian assignment on keypoint distances, with a miss penalty and maximum match range of 200 px (in the 640 × 360 frame). An unmatched track is treated as disappeared and an unmatched detection starts a new track. **No re-identification**: fragmentation directly causes ID switches. The authors name visual identity models as future work. — [Rodriguez et al. 2022](https://www.frontiersin.org/articles/10.3389/fcomp.2021.769338/full)
- Tracking accuracy on 1,200 frames (60 s): 6,687 detections in 79 GT tracks. "All ground-truth tracks were mostly tracked" (> 80 % of their length), with 0 FP, 20 misses, 10 fragmentations and 12 ID switches. Density is low, 8–30 bees. — [Rodriguez et al. 2022](https://www.frontiersin.org/articles/10.3389/fcomp.2021.769338/full)
- Event rule: a virtual line across the ramp. Exit = the track starts inside the ramp and ends past the line; entrance = the reverse. Walking = starts and ends in the middle zone. **Tracks that start and end at the borders are ignored.** Tracks shorter than 5 frames are discarded. — [Rodriguez et al. 2022](https://www.frontiersin.org/articles/10.3389/fcomp.2021.769338/full)
- Event accuracy (Table 3, 10 h of video, tagged bees only): entrances 99/106 correct (93.4 % recall; 3 typed as exit, 4 as noise); exits 83/102 correct (81.4 % recall; 3 typed as entrance, **14 as noise**). Precision derived from column totals: about 97 % for both. — [Rodriguez et al. 2022](https://www.frontiersin.org/articles/10.3389/fcomp.2021.769338/full)
- Long-run tag consistency over 8 days (> 72 h): 86 % of tracks had all tag reads with the same ID. — [Rodriguez et al. 2022](https://www.frontiersin.org/articles/10.3389/fcomp.2021.769338/full)

**Sledevič et al. 2025, "Visual recognition of honeybee behavior patterns at the hive entrance", PLOS ONE 20(2):e0318401 [full text, first 100k characters]**
- Setup: camera 30 cm above **eight landing boards**, 50 fps, 1920 × 1080. This is closest to ours: top-down landing board at high fps. Bee size in pixels and bees per frame are not reported. Tracking set: 17,162 tracks in 21,946 frames (about 438 s). — [Sledevič et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11856287/)
- Trackers on YOLOv8 detections (Table 4, detection threshold 0.3) — [Sledevič et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11856287/):

  | Tracker | MOTA | HOTA | IDF1 | ms/frame |
  |---|---|---|---|---|
  | BoT-SORT | 0.79 | 0.64 | 0.79 | 21.0 |
  | ByteTrack | 0.79 | 0.62 | 0.76 | 1.7 |
  | StrongSORT | 0.77 | 0.64 | 0.78 | 27.3 |
  | Deep OC-SORT | 0.78 | 0.64 | 0.80 | 34.3 |
  | OC-SORT | 0.77 | 0.63 | 0.77 | 2.1 |

  ByteTrack was chosen for speed. Re-ID trackers (StrongSORT, Deep OC-SORT) give at most +0.04 IDF1.
- Behaviour classes are rule-based (foraging, fanning, washboarding, defence) from speed, direction and duration thresholds; overall accuracy is 87 %. Foraging errors (9 %) come from bees that "linger, move slowly along nonlinear paths, or land outside the zone". — [Sledevič et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11856287/)
- Lost tracks: no recovery method. A bee hidden for 1 s got a new ID, and a defender lost for 3 s was put down to overlap. Occlusion can mean a bee is "mistakenly assigned to the nearest bee". Limitations named: ID switches from fast motion and similar appearance; YOLOv8m-seg mask precision only 83 %. — [Sledevič et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11856287/)

**Nguyen & Reschke 2026, "Bee Detection and Tracking at Hive Entrance using YOLO11 and ByteTrack", arXiv 2608.23213 [preprint, full text]**
- YOLO11 + ByteTrack, trained partly on the Sledevič landing-board dataset (Mendeley v6). Evaluated on a single 30-s, 25 fps side-view stock video. In: 43/47 bees counted (91.5 %); out: **7/30 (23.3 %)**. — [Nguyen & Reschke 2026](https://arxiv.org/abs/2608.23213)
- Counting rule: a rectangular counting box. IN/OUT is scored when the box-centre of a track crosses the box boundary, and repeated crossings count separately. A box is said to be more robust than a single line to bees oscillating near the entrance. — [Nguyen & Reschke 2026](https://arxiv.org/abs/2608.23213)
- Tuned ByteTrack: track_high_thresh 0.15, track_low_thresh 0.03, new_track_thresh 0.15, **track_buffer 50** (default 30), match_thresh 0.85. The trade-off they report: longer buffers preserve fast bees but increase wrong associations. Errors named: ID switches "when several bees were close to each other near the entrance", 1–2-frame drop-outs from partial occlusion, motion blur of departing bees. — [Nguyen & Reschke 2026](https://arxiv.org/abs/2608.23213)

**Other entrance counters [abstract/search]**
- Insects 2024, "A Honey Bee In-and-Out Counting Method Based on Multiple Object Tracking Algorithm": best combination YOLOv8m + OC-SORT with a counting box, F1 91.49 % incoming and 89.08 % outgoing; the box beat a virtual line. Videos from only two hives. The full text returned 403; numbers come from the search summary and from the Nguyen & Reschke related-work section. — [Insects 2024](https://www.mdpi.com/2075-4450/15/12/974); [Nguyen & Reschke 2026](https://arxiv.org/abs/2608.23213)
- Ngo et al. 2021 (Comput. Electron. Agric. 187:106239): entrance camera, lightweight detector + classifier + tracker. Pollen/non-pollen F1 0.94; mean absolute percent error 8.45 % for pollen-bearer counts and 10.55 % for total incoming counts. — [dblp record](https://dblp1.uni-trier.de/rec/journals/cea/NgoRYL21.html) (abstract-level only)
- Stingless bees, YOLO + OC-SORT on an edge device: 85.0 % accuracy incoming and 66.7 % outgoing against manual counts. OUT is counted only when a track moves from the hive zone out through a buffer zone. — [Yunus et al. 2026, EPJ Web Conf. 377:02010](https://www.epj-conferences.org/articles/epjconf/pdf/2026/33/epjconf_ips2026_02010.pdf) (search summary)
- Kulyukin & Mukherjee (BeePIV and the earlier DPIV paper): no per-bee tracking. Particle image velocimetry on motion frames, with displacement vectors classified as incoming/outgoing/lateral. Evaluated on twelve 30-s videos (8,928 frames) against manual counts, reported only as "closer to human counts" than their earlier method. A survey criticises the missing accuracy analysis. — [Kulyukin & Mukherjee, Appl. Sci. 2020](https://mdpi.com/2076-3417/10/6/2042); [beehive-monitoring survey](https://arxiv.org/pdf/2208.00085)
- Chiron et al. 2013 (EURASIP J. Image Video Process. 2013:59): stereo 3D tracking of flying bees at the entrance with a Kalman filter and Global Nearest Neighbour association, said to beat standard 2D approaches. The number was not retrieved. — [Chiron et al. 2013](https://doi.org/10.1186/1687-5281-2013-59)

### Inferences
- **Departures are the hard case everywhere.** Exit recall 81.4 % vs. entrance 93.4 % (Rodriguez); 23 % vs. 91 % OUT/IN (Nguyen); 66.7 % vs. 85 % (stingless). In those works "exit" means flying off. For us the ambiguous event is the other one: a bee vanishing *into* the slit inside a crowd. Our ambiguity therefore comes from density at the slit, not from flight speed.
- **Published practice keeps a third outcome.** Rodriguez's "noise" class (14 of 102 exits) and the "ignore border-to-border tracks" rule never force an ambiguous end into "entered" or "lost". For a KM estimate this means: type a track end as "entered" (an observed end) only when the evidence is positive, otherwise censor it, and report the share under both rules plus a calibrated middle rule. This also holds the other way: the share's sensitivity (0.33 to 0.97) is itself a result worth showing, since no published entrance system faced or reported it.
- **Re-ID trackers help little on top-down boards.** On the Sledevič landing boards the appearance-based trackers gain at most +0.04 IDF1 over ByteTrack, which fits our finding that stitching, not the base tracker, is the lever.
- **Our 59.94 fps is not the bottleneck.** It is higher than all of these (20, 25, 50 fps). Density (~90 vs. 8–30 bees) and bee size (40 px) are the differences that matter.
- **The counting box is the transferable idea for typing.** Typing should depend on the crossing of a narrow slit band by the track's last positions (a box/zone with hysteresis), not on a single last point near a line.

### Gaps
- No entrance paper reports densities near ours (~90 bees, crowds at the slit) or a rule for tracks lost inside a crowd at the entrance. No paper treats lost-at-entrance tracks as censored observations.
- Magnier et al. (bee hive traffic monitoring) could not be located in this session; the search returned nothing under that name.
- The full text of the Insects 2024 counter and of Ngo et al. 2021 could not be read (403 / abstract only), so how they handle tracks lost at the entrance is unknown. BeeLivingSensor and commercial bee counters: no primary technical source found.
- The Sledevič 2025 confusion matrix (Fig. 14) is an image and was not read, so per-class accuracy for the non-foraging classes is missing.

## Inside-hive markerless and marker-based tracking (Bozek, BeesBook): numbers and the tricks that made them work

### Takeaway
The best markerless result, Bozek et al. 2021, recovers about 79 % of bee trajectories over 5 min. It uses **the same metric as our "mostly tracked"**: the same bee for ≥ 80 % of the time span. Three things made it work: segmentation that keeps partly hidden bees as their own class, a learned appearance embedding for re-linking after occlusion, and **context-dependent gap tolerances: 1 s near the entrance, 3 s on the comb, 10 s for bees in cells**. Marker-based BeesBook shows that a learned tracklet-linking step (random forest) lifts complete tracks from 26.5 % to 70.4 %, close to its 77.6 % ceiling.

### Cited Findings
**Bozek et al. 2021, "Markerless tracking of an entire honey bee colony", Nat. Commun. 12:1733 [full text, first 100k characters]**
- Setup: 5120 × 5120 px (downsampled by 2) or 4K cameras at 30 fps under 850 nm IR, in observation hives with bees on one comb side. Tracking runs on 5-min clips downsampled to **10 fps**. 805–1,316 detected bees per colony. The matching parameter implies a bee about 80 px long, so they work at roughly twice our resolution and a sixth of our frame rate. — [Bozek et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7979864/)
- Detection: a modified U-Net segments background / full bee / **"cell-bee"** (only the abdomen visible) and regresses orientation. It uses the previous frame as input and has about 94 % fewer parameters than the original U-Net. TPR about 0.96, FPR about 0.14, orientation error about 9.7°, position error < 10 % of body width. — [Bozek et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7979864/)
- Linking: greedy position matching with distance cutoffs and a bonus for longer trajectories, plus an **Inception V3 embedding (64-d, triplet loss)**. A candidate match must pass an appearance cutoff (1.75) before position and length terms are combined. Not recurrent; a recurrent motion model is named as future work. — [Bozek et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7979864/)
- **Gap tolerance by context: 10 s for cell-bees, 1 s near the hive entrance, 3 s elsewhere.** Bees that leave the hive cannot be re-identified on return. — [Bozek et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7979864/)
- Accuracy: about 79 % of trajectories over 5 min across five hives. 77 % on the held-out hive S5 and 70–86 % across leave-one-out runs, checked by hand. "Correct" means the same bee is identified for ≥ 80 % of the time span. No ID-switch rate is reported. Runtime: about 1 h per 5-min recording on 4 GPUs and 36 CPU cores. — [Bozek et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7979864/)
- Lessons the authors report: background masking and rotation augmentation did not help. **Tightly cropped images matched worse**, which suggests background, legs and wings carry identity information. — [Bozek et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7979864/)
- Earlier versions [abstract/search]: the 2018 preprint reconstructed about 46 % of trajectories over 5 min and > 71 % of tracks for ≥ 2 min. The CVPR 2018 version added a recurrent component that exploits temporal regularity. — [Bozek et al. 2018 arXiv](https://arxiv.org/pdf/1812.11797); [Bozek et al. CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Bozek_Towards_Dense_Object_CVPR_2018_paper.pdf)

**Boenisch et al. 2018, "Tracking All Members of a Honey Bee Colony Over Their Lifetime Using Learned Models of Correspondence", Front. Robot. AI 5:35 (BeesBook) [full text]**
- Setup: 12 MP cameras at **3 Hz**, 12-bit tags without error correction, about 2,000 marked bees over 10 weeks, 3.6 billion detections. — [Boenisch et al. 2018](https://www.frontiersin.org/article/10.3389/frobt.2018.00035)
- Step 1: frame-to-frame linking with a linear SVM on distance, orientation difference and ID-probability distance; Hungarian assignment; 36,045 training pairs. Step 2: tracklet merging with a random forest on 6 features selected from 31 (ID similarity, endpoint distance, forward and backward extrapolation error, orientation difference, ID confidence); 1,021,848 training pairs, 7.4 % positive. **Maximum gap: 14 time steps (about 4 s)**, which covers 99.76 % of GT gaps. — [Boenisch et al. 2018](https://www.frontiersin.org/article/10.3389/frobt.2018.00035)
- Results (Table 2) — [Boenisch et al. 2018](https://www.frontiersin.org/article/10.3389/frobt.2018.00035):

  | Metric | Baseline | Step 1 | Step 2 | Perfect tracking |
  |---|---|---|---|---|
  | Incorrect detection IDs | 13.3 % | 3.9 % | 1.9 % | 0.6 % |
  | Incorrect track IDs | 63.5 % | 27.2 % | 18.2 % | 8.2 % |
  | Complete tracks | 10.2 % | 26.5 % | 70.4 % | 77.6 % |

  The remaining errors sit in very short tracklets.

### Inferences
- **Same metric, same population type, different conditions.** Bozek's 77–79 % (≥ 80 % of 5 min) is directly comparable to our 44 % val / 30–36 % test mostly-tracked. Their advantages: about 2× the pixels per bee, IR light without shadows, a glass-limited single layer of bees, and a learned appearance embedding. Their disadvantage: 10 fps. A gap of about 35 points is therefore plausible from resolution, light and stacking alone; it does not mean the pipeline is badly built.
- **Bozek's zone-dependent gap tolerance is the closest published analogue to our slit-typing problem.** They treat a disappearance near the entrance differently (a short 1-s tolerance, so a bee that vanishes there is assumed gone) from a disappearance elsewhere. We can encode the same idea: near the slit, a lost track is "entered" only if the last frames show it moving into the slit band; elsewhere, a loss is "lost in crowd" (censored) and may be stitched over a longer gap.
- **BeesBook's two-step learned linking is what `36f_link_model.py` already does.** Their gain (+44 points of complete tracks from step 2) came with about 1 M training pairs and tag IDs as the strongest feature. Without tags, our learned link model can only use motion and appearance, so expect a smaller gain.
- **Crops with context** (Bozek's finding) are worth one check for `36e_bee_identity.py`, if our identity crops are tightly masked.

### Gaps
- The Bozek 2021 text after 100k characters (methods appendix) was not read, so the exact entrance-zone definition and the size of the 1-s/3-s/10-s effect on accuracy are unknown.
- No published inside-hive work reports accuracy as a function of crowd density in a form we could compare with our crowd-at-slit losses.

## Ants and other insects in dense groups: how full occlusion and overlapping animals are handled

### Takeaway
anTraX (Gal et al. 2020) does not try to split touching animals. It **keeps merged blobs as "multi-animal tracklets"**, builds a tracklet graph, and **propagates identities through merges and splits only where this is unambiguous**, stopping at any contradiction. This raises the assignment rate from 0.24–0.28 to 0.81–0.93 on dense colour-tagged ant datasets at about 1–2 % error. Its validation protocol, 500 random yes/no human checks with Clopper–Pearson CIs, fits our label budget.

### Cited Findings
- Setup: 9 benchmark datasets (4 ant species, *Drosophila*), 6–36 animals with colour tags, **10 fps** (flies 18 fps), 10–26 px/mm, 1.3–24 h each. — [Gal et al. 2020, eLife 9:e58145](https://elifesciences.org/articles/58145)
- Segmentation is conservative: "some ants are not distinguishable from their neighbors even for the human eye … the algorithm takes a conservative approach and leaves those cases unsegmented". Blobs are linked by optical flow, which the authors found more accurate than overlap or Hungarian linking. Merged blobs form multi-animal tracklets. When the animals are segmented apart again, new single-animal tracklets begin. — [Gal et al. 2020](https://elifesciences.org/articles/58145)
- IDs are propagated on the graph only when unambiguous: "propagation is halted whenever an ambiguity or contradiction arises". Rules are changed for tracklets that start or end where animals can enter or leave the tracked area. — [Gal et al. 2020](https://elifesciences.org/articles/58145)
- Output carries a **location-type flag** (direct, inferred single-animal, multi-animal). Velocity and orientation are "only meaningful for single-animal tracklet data", while spatial measures can use approximate multi-animal positions. — [Gal et al. 2020](https://elifesciences.org/articles/58145)
- Validation: random uniform subsampling of assignments. A human labels each as correct/incorrect/can't say until 500 are labelled; the error is reported with a 95 % Clopper–Pearson CI. — [Gal et al. 2020](https://elifesciences.org/articles/58145)
- Results (Table 2), assignment rate and error without → with graph propagation — [Gal et al. 2020](https://elifesciences.org/articles/58145):
  - J16 (16 ants, 960 × 720 webcam): 0.28 → 0.93; error 0.012 → 0
  - A36 (36 ants): 0.24 → 0.81; error 0.014 → 0.006
  - C32 (28 ants): 0.26 → 0.79; error 0.042 → 0.022
  - G6×16: 0.57 → 0.89; error 0.122 → 0.078
  - **V25 (open ROI, ants can leave): 0.07 → 0.48** (the upper bound is the time present in the ROI); error 0.058 → 0.012
  - Flies D16: 0.89 → 0.997; error 0.004 → 0
- A reviewer noted that tracklets were used before, so the novelty is the graph propagation combined with CNN classification. — [eLife peer reviews](https://elifesciences.org/articles/58145/peer-reviews)

### Inferences
- **Our "bee under bee" case is anTraX's multi-animal tracklet.** Instead of letting ByteTrack kill the hidden bee's track and start a new one, we can mark the period as "merged with track k" when a track dies inside or next to another bee's mask and a new track is born from that mask within a few seconds. Then link through the merge (one in, two out). This is a rule over existing masks and tracks, with no new model, so it fits 3 days on a Mac.
- **Conservative propagation fits survival analysis.** Where the graph is ambiguous, leave the track end censored rather than guess. anTraX's open-ROI dataset (V25, rate 0.48) shows that open boundaries, like our slit, are exactly where coverage drops.
- **The anTraX validation protocol is transferable 1:1 and cheap.** About 500 random yes/no checks with a Clopper–Pearson CI is roughly 1 h of clicking. It matches our yes/no link-question app (`36h_link_questions.py`) and lecture rule S.40–44 (metrics as distributions, state n). It can validate **the typing rule for slit-lost tracks** directly: sample random track ends near the slit and ask "went into the hive / still on the board / can't say".
- Colour tags drive anTraX's ID classifier, so its error rates are not reachable for unmarked bees. The transferable parts are the graph logic and the validation design.

### Gaps
- Imirzian et al. and Haalck et al. 2023 ("CATER" or similar) were not searched within the tool budget. idTracker.ai and TRex (also used for dense insects) were not covered.
- *Drosophila* group tracking beyond the anTraX benchmarks was not covered.

## Dwell / residence time from fragmented tracks, and duration estimates without full identity

### Takeaway
Ecological camera work estimates **mean residence time** from tracks (Bjerge et al. 2022, insects on flowers) without describing a fragmentation correction. Identity-free methods (time in front of camera, random encounter models, residence time from counts) estimate density or *mean* stay, not a share above a threshold. We found **no published insect study** that uses survival analysis with censoring for lost tracks. An identity-free cross-check of the *mean* stay is possible with Little's law (our inference, not verified in a source this session).

### Cited Findings
- Bjerge, Mann & Høye 2022 (Remote Sens. Ecol. Conserv. 8:315–327): camera system with deep learning detection and classification; the ICT tracking algorithm runs at 0.33 fps. 2,994 insect tracks over 98 days; 89 % AP for track classification on 504 hand-verified tracks. Track data were used to estimate **mean residence time** of flower visitors in the field of view, which varied among taxa and, for honeybees, through the season. — [Bjerge et al. 2022 (DOAJ record)](https://doaj.org/article/3d542d0bcbac47aba1503befd34c64d3) [abstract/search]
- Time In Front of the Camera (TIFC, Becker et al. 2022): estimates animal density from the time animals spend in view, without individual identification. — [Becker et al. 2022](https://arxiv.org/pdf/2108.13572) [abstract/search]
- Random Encounter Model: density from encounter rate, movement speed and detection area, without identification. — [Rowcliffe-type REM, generalised](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4974944/) [abstract/search]
- A search summary points to Drever & Hrachowitz (2017), who estimate stopover residence time of migrating birds from daily count series with hydrological residence-time concepts. **Unverified: no primary URL was retrieved.** — (search summary only; see Gaps)

### Inferences
- **Little's law cross-check (standard queueing result, L = λW; not sourced in this session).** Mean number of bees on the board L (from detection counts per frame, no identity needed) divided by the arrival rate λ (landings per second, countable from track starts at the board edge, which are robust because the bee is alone in the air) gives the mean stay W. This holds for a stationary window regardless of tracking breaks. It can check whether the tracked mean stay is plausible, and it constrains the two-process mixture (mean = p·μ_linger + (1−p)·μ_pass). With μ_pass and μ_linger estimated from well-tracked stays, it implies a share p that never touches the slit-typing rule. It gives the mean only, so the share > 12 s still needs the shape assumption of the mixture. Caveats: L must count only bees that arrived by flight in that window, or at least use the same population as λ; bees that walk out of the hive and back in break the "arrival" definition; a 5-min window must be close to stationary.
- **The fragmentation bias in mean residence time runs one way.** Broken tracks shorten observed stays, so Bjerge-style means are lower bounds unless the fragments are linked. This is the same direction as our "lost = entered" rule (share 0.33), while "lost = censored" overshoots (0.97). The truth (0.63) lies between, consistent with each rule being biased in its own direction.

### Gaps
- No insect or animal-tracking paper was found that treats lost tracks as right-censored in Kaplan–Meier, or that models the censoring type (entered vs. lost) with its own classifier. This seems to be an open niche, and a point for the "smart" slide.
- Bjerge et al.'s handling of fragmented tracks (an insect leaving and returning) was not verified; only the abstract was read.
- Drever & Hrachowitz 2017 and any explicit Little's-law use for insects were not verified with a primary source.

## Transferable to us (~1 h of new labels, ~3 days on a Mac) — summary for the report writer
All points below are inferences from the cited findings above; they are not results from the papers.
1. **Zone-dependent typing of track ends** (Bozek's 1 s / 3 s / 10 s idea; the counting-box idea of Nguyen & Reschke and Insects 2024). Define a slit band with hysteresis. Type an end as "entered" (observed end) only if the last N positions move into the band and the mask shrinks or is cut at the slit; otherwise censor it. Tune band width and N on val clicks, choosing the rule by **typing accuracy, not by the resulting share**.
2. **A third outcome, "unknown", plus bounds** (Rodriguez's noise class; anTraX's halt-on-ambiguity rule). Report the KM share under "unknown = entered", "unknown = censored" and the calibrated rule. This makes the 0.33–0.97 sensitivity a visible, honest result.
3. **Random-audit validation of the typing rule** (anTraX protocol). About 300–500 random slit-lost ends labelled yes/no/can't-say in about 1 h. Report typing accuracy with a Clopper–Pearson CI. Reuses the `36h` web app pattern.
4. **Merge-aware stitching** (anTraX multi-animal tracklets). A track that dies inside or touching another bee's mask, with a new track born from that mask within a few seconds, is a merge/split candidate, not a death. Feed these as candidates to the existing link model (`36f`).
5. **Identity-free plausibility check** via L = λW on the same 5-min windows as `50_share.py` (our inference).
6. **Expectation setting for slides:** markerless state of the art inside the hive is about 79 % (≥ 80 % of 5 min) at about 80 px, 10 fps, IR light, single layer. The closest landing-board benchmark (Sledevič 2025, 50 fps, 1080p) reaches IDF1 0.76–0.80 with off-the-shelf trackers. Our 44 % / 30–36 % sit below, under harder density (~90 bees with stacking at the slit) and lower resolution (~40 px).
