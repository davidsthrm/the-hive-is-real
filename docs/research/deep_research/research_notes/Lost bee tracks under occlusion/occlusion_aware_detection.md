# Occlusion-aware and amodal detection for dense tracking of identical small animals

Scope: methods that make a fully or partly hidden (or merged) bee detectable again at the DETECTION level. Our measured failure (from the assignment): in 73 % of track deaths the spot holds a normal-size mask of the bee on top, merged double masks only 15 %; 87 % of identity losses follow within 1 s of an occlusion. Already tried and failed (not re-proposed): 2-means splitting of merged masks; NMS IoU 0.8/0.9 and NMS-free head (duplicates); greying vs crowd class vs no marking (tie at frame level).

Feasibility bar: ~3 days, Mac M4 Pro + free Kaggle T4, at most ~1 h new hand labels, Ultralytics 8.4 YOLO26.

## Q1. Amodal instance segmentation / occlusion-aware segmentation (KINS, BCNet, ORCNN, amodal video): do they work for small, same-class, heavily overlapping objects, and what labels do they need?

### Takeaway
BCNet-style "bilayer" occlusion modelling gives only ~1–2 mask AP on occluded COCO objects, needs a two-stage Detectron2-type detector (not Ultralytics), and still only segments objects that are partly visible; true amodal methods (KINS-style) need amodal labels we do not have. None of them can create a detection for a bee that is fully covered, which is our dominant case (73 %), so they do not fit the 3-day bar and would not address the main failure.

### Cited Findings
- BCNet models an image as two overlapping layers: a top GCN layer for the occluder and a bottom GCN layer for the partly occluded instance, decoupling occluder and occludee boundaries; tested on one-stage (FCOS) and two-stage (Faster R-CNN) detectors; code at github.com/lkeab/BCNet — [Ke et al., CVPR 2021, arXiv 2103.12340](https://arxiv.org/abs/2103.12340)
- BCNet does not need amodal masks: occluder boundary/mask targets "can be readily computed from mask annotations" of the overlapping visible instances — [BCNet full text (ar5iv)](https://ar5iv.labs.arxiv.org/html/2103.12340)
- Reported gains (ResNet-50-FPN, COCO val): Faster R-CNN baseline 33.45 → BCNet 34.61 mask AP; FCOS 33.01 → 33.62 mask AP. COCO-OCC (occluded subset): Mask R-CNN 29.67 → BCNet + Faster R-CNN 31.71 AP, 32.89 AP with extra synthetic occlusion data. KINS (amodal): 27.30 seg AP vs best baseline 26.81. Parameters +3 M (51.0 → 54.0 M FCOS). No runtime reported. Baselines differ between tables in the paper (inconsistent) — [BCNet full text (ar5iv)](https://ar5iv.labs.arxiv.org/html/2103.12340)
- The bilayer idea has been carried to overlapping same-class small animals: BR-Net splits clustered C. elegans into overlapping and non-overlapping regions with a bilayer module, trained fully supervised on real images (rotation/crop/flip augmentation) — [Ding et al., arXiv 2411.17557](https://arxiv.org/pdf/2411.17557)
- WormSwin (Deserno & Bozek 2023) segments overlapping C. elegans, is trained on synthetic images made by cutting worms out of annotated frames and pasting them on backgrounds, and the authors state it infers an individual body outline in overlapping/occluded configurations — [WormSwin, Sci. Rep. 2023 (PMC)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10328995/) (full text could not be fetched; numbers not verified)
- Bee-specific precedent: Bozek et al. labelled bees partly hidden inside comb cells as a separate "abdomen" class (circle on the visible abdomen) next to "full bee"; full/partial confusions occurred in ~20 % of cases and the authors call the distinction "often disputable" — [Bozek et al., CVPR 2018 (ar5iv)](https://ar5iv.labs.arxiv.org/html/1712.08324)

### Inferences
- What these methods buy is better masks for *partly* visible instances. Our failure is a missing detection of a bee that is mostly or fully covered (normal-size mask of the top bee in 73 % of track deaths). A bilayer head needs a proposal for the hidden bee first; with no proposal it has nothing to refine.
- Amodal labels (full outline of the hidden bee) cannot be hand-drawn reliably for a fully covered bee, and drawing them for partial cases would exceed the 1-h labelling budget and break the frozen annotation policy v1.2 (a new policy version would be needed).
- Porting BCNet into YOLO26-seg is research-level work (custom mask head, two-stage proposals); Detectron2 on Mac/T4 with 40 frames is possible in principle but not in 3 days with a fair comparison. Verdict: does not fit the bar.
- The Bozek "partial bee" class is the cheapest amodal-like idea: a second class "partly hidden bee" for the visible part (head or abdomen sticking out). But it needs new labels inside crowds, which our policy greyed out, and Bozek reports ~20 % class confusion even with large data.

### Gaps
- KINS (Qi et al. CVPR 2019) and ORCNN (Follmann et al. WACV 2019) primary papers were not fetched in this pass; their label requirements (amodal masks) are from background knowledge and unverified here, as are their numbers.
- Amodal video methods (e.g. tracking-based amodal completion) were not covered; I found no amodal method evaluated on small, same-class, top-down animals.
- WormSwin mask AP on overlapping worms and the synthetic-vs-real comparison could not be retrieved (PMC blocked automated fetch).

## Q2. Crowd detection for heavily overlapping same-class objects (CrowdDet, repulsion loss, Soft-NMS, Adaptive NMS, set-based NMS-free): reported gains and relevance to merged/overlapping bees

### Takeaway
CrowdDet ("one proposal, multiple predictions", K = 2, EMD loss + Set NMS) gives +4.9 AP on CrowdHuman for a two-stage FPN, but only +0.7 AP when transplanted to the one-stage RetinaNet; it targets the case where two *visible* overlapping boxes are suppressed by NMS. That is our minority case (merged double masks 15 %), our NMS experiments already explored this axis, and it is not available in Ultralytics. Low expected value for us.

### Cited Findings
- CrowdDet core idea: each proposal predicts a *set* of K correlated instances; EMD loss matches the K predictions to ground truth; Set NMS skips suppression between boxes from the same proposal. K = 2 in all main experiments; K = 3 gave no further gain (90.7 AP / 41.6 MR⁻² / 82.1 JI) — [Chu et al., CVPR 2020 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2003.09163)
- CrowdHuman val (AP / MR⁻² / JI): FPN + NMS 85.8 / 42.9 / 79.8; FPN + Soft-NMS 88.2 / 42.9 / 79.8; CrowdDet w/o refinement 90.3 / 42.2 / 82.0; CrowdDet with refinement 90.7 / 41.4 / 82.3; Cascade R-CNN 86.2 / 40.2 / 80.4 → + CrowdDet 90.6 / 38.7 / 83.9 — [Chu et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2003.09163)
- Adaptive NMS as reported in its own paper (quoted in CrowdDet): FPN 83.1 AP / 52.4 MR⁻² → AdaptiveNMS 84.7 / 49.7 on CrowdHuman — [Chu et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2003.09163)
- CityPersons MR⁻² (lower is better): FPN + NMS 11.7, Soft-NMS 11.8, CrowdDet 10.7, Adaptive-NMS 10.8, Repulsion Loss 11.6 (different training protocols, the paper warns comparison may be unfair) — [Chu et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2003.09163)
- On COCO (not crowded) the gain is small: FPN 37.5 AP → CrowdDet 38.5 — [Chu et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2003.09163)
- One-stage transfer (RetinaNet, each anchor predicts two instances, focal loss in EMD): 82.0 / 56.3 / 73.2 → 82.7 / 54.7 / 74.0 (AP / MR⁻² / JI) — [Chu et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2003.09163)

### Inferences
- The crowd-detection literature solves "two visible, overlapping people, one box is killed by NMS". Our NMS 0.8/0.9 and NMS-free runs already probed that axis and produced duplicates rather than recovering hidden bees, which fits the diagnosis: in 73 % of losses there is no second visible instance for a second box to latch on to.
- The one-stage gain (+0.7 AP on RetinaNet) is the relevant number for YOLO-type detectors and is small; YOLO26 has an NMS-free one-to-one head, so CrowdDet's Set NMS does not even apply directly. Implementing a K = 2 head with an EMD-style set loss in Ultralytics is several days of custom code with uncertain gain. Verdict: does not fit the bar.
- Soft-NMS is the only cheap item (post-processing, no retraining): +2.4 AP on CrowdHuman but zero change in MR⁻² and JI, i.e. it reorders scores rather than finding new people. For us it would mostly behave like the high-IoU NMS we tried (keeps overlapping duplicates). Low priority; at most a 1-hour val check.

### Gaps
- Repulsion Loss (Wang et al. CVPR 2018) and Adaptive NMS (Liu et al. CVPR 2019) primary papers were not fetched; their numbers above are as quoted by CrowdDet.
- Did not find any crowd-detection method evaluated on insects or other small top-down same-class animals.

## Q3. Video object detection using neighbouring frames (FGFA, SELSA, MEGA, TransVOD, temporal smoothing) and tracking-by-query (MOTR, MOTRv2, MeMOTR) for briefly occluded objects; animal results

### Takeaway
Temporal feature aggregation clearly helps weak or occluded objects in benchmarks (MEGA: 75.4 → 82.9 mAP on ImageNet VID, +1.6 more with box-level re-scoring), and query-based trackers lift association a lot on look-alike dancers (MOTRv2 HOTA 69.9 vs ByteTrack 47.7 on DanceTrack). But both need heavy, non-Ultralytics training (MOTR: 8 GPUs) and MOTRv2 itself names "two individuals cross paths" as a failure. Only lightweight temporal ideas fit our bar: score re-weighting along tracks (Seq-NMS/BLR style) or feeding the previous frame as extra input (the Bozek honeybee recurrent trick).

### Cited Findings
- ImageNet VID, ResNet-101, end-to-end: single-frame 75.4 mAP, FGFA 76.3, SELSA 80.3, MEGA 82.9. With box-level re-scoring post-processing (BLR) MEGA reaches 84.5 (+1.6). Runtime per frame: single-frame 64 ms vs MEGA 114.5 ms — [Chen et al., MEGA, CVPR 2020 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2003.12063)
- Post-processing-only temporal methods (Seq-NMS, BLR) find high-scoring paths through the video and re-score boxes along them; MEGA paper lists FGFA 78.4 and SELSA 80.5 mAP with such post-processing (vs 76.3 / 80.3 end-to-end) — [MEGA (ar5iv)](https://ar5iv.labs.arxiv.org/html/2003.12063)
- MOTRv2 on DanceTrack test (HOTA / DetA / AssA / MOTA / IDF1): MOTRv2 69.9 / 83.0 / 59.0 / 91.9 / 71.7; ByteTrack 47.7 / 71.0 / 32.1 / 89.6 / 53.9; MOTR 54.2 / 73.5 / 40.2 / 79.7 / 51.5 — [Zhang et al., MOTRv2, CVPR 2023 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2211.09791)
- MOTRv2 mechanics: YOLOX detections (score > 0.05) become anchored queries with a score encoding; 10 learnable anchors are added to recover objects YOLOX misses; previous-frame predicted boxes are carried as anchors; a post-process links tracks ending/starting 20–100 frames apart — [MOTRv2 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2211.09791)
- MOTRv2 cost: MOTR trained on 8 GPUs, batch 1 per GPU; DanceTrack joint training used 41,796 DanceTrack + 19,370 CrowdHuman samples; inference 6.9 FPS on a 2080Ti (YOLOX 25 FPS + MOTR 9.5 FPS). Limitation stated: duplicated track queries "when two individuals cross paths" — [MOTRv2 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2211.09791)
- Honeybee precedent for temporal detection: Bozek et al. concatenate the previous frame's penultimate-layer features with the next frame (recurrent U-Net, 1.9 M parameters); detection stayed ~96 % true positives with or without recurrence, but orientation error fell from 34° to 15° and directed-axis error from 22° to 12°; 720 labelled frames, 375,698 bees (crowd-sourced labels); tracking judged only qualitatively — [Bozek et al., CVPR 2018 (ar5iv)](https://ar5iv.labs.arxiv.org/html/1712.08324)

### Inferences
- MEGA-style feature aggregation helps an object that is *weak* in one frame but visible in neighbours. Our hidden bee is absent for several frames under another bee (losses within 1 s of occlusion), so even an aggregated feature has nothing to attend to in the occluded frames; at best it helps the entry/exit frames where the bee is half visible. In Bozek's bee data, recurrence did not raise detection rate (~96 % both), only orientation.
- MOTRv2 is the most relevant big result (identical-looking dancers, +22 HOTA over ByteTrack, mostly association: AssA 59.0 vs 32.1), but 8-GPU training, 40 training videos with full box tracks, and crossing duplicates as a named weakness put it far outside the bar. We also have no dense track GT for training (only stay GT clicks).
- What fits the bar: (a) track-level score re-weighting (Seq-NMS/BLR idea): keep low-confidence detections (ByteTrack already uses a low-score second pass) and boost those lying on an existing track path; post-processing only, CPU, <1 day; (b) previous-frame input: stack frame t-1 (or a difference image) as extra channels. Whether Ultralytics 8.4 supports a non-3-channel input end-to-end with pretrained weights is unverified; it would require retraining on Kaggle and changes the frozen detector, so it is a new model, not a fix.

### Gaps
- TransVOD, MeMOTR and FGFA/SELSA primary papers were not fetched; no motion-speed or occlusion-specific breakdown was found in MEGA.
- Found no video object detection or query-based tracking result on insects or other dense identical animals.
- Unverified whether Ultralytics YOLO26 can train with multi-frame (e.g. 6- or 9-channel) input while keeping pretrained weights.

## Q4. Synthetic data / copy-paste to teach a detector overlapping instances; can we synthesise overlapping-bee images from our 40 labelled frames without new labels?

### Takeaway
This is the one detection-level idea that fits the bar and attacks the training-data cause (the detector never saw separated bees inside crowds). Simple Copy-Paste gains are largest in the low-data regime (+6.9 box AP at 10 % of COCO over standard jitter), it handles occlusion by updating the masks of partly covered objects and dropping fully covered ones, and WormSwin shows cut-and-paste synthesis for overlapping same-class small animals. Ultralytics has a built-in `copy_paste` flag, but (unverified) its default behaviour avoids overlaps, so a small custom offline synthesis script is needed to create bee-on-bee occlusions.

### Cited Findings
- Simple Copy-Paste: objects from a random second training image are pasted onto the main image; "pasting objects randomly is good enough"; COCO results 57.3 box AP / 49.1 mask AP (+1.5 / +0.6 over previous SOTA); +3.6 mask AP on LVIS rare categories over the LVIS 2020 winner — [Ghiasi et al., CVPR 2021, arXiv 2012.07177](https://arxiv.org/abs/2012.07177)
- Low-data regime: at 10 % of COCO, copy-paste adds +6.9 box AP over standard scale jittering and +4.8 over large scale jittering (the intro quotes "~+10 AP", which the paper does not reconcile); gains grow with longer schedules (+1.0 AP for Mask R-CNN at 48 epochs); LSJ + copy-paste from scratch used 576 epochs — [Ghiasi et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2012.07177)
- Occlusion handling: fully occluded original objects are removed and the masks/boxes of partly occluded ones updated; Gaussian alpha blending made no difference (50.0 box / 43.7 mask AP either way) — [Ghiasi et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2012.07177)
- BCNet adding synthetic occlusion data raised COCO-OCC from 31.71 to 32.89 AP — [BCNet (ar5iv)](https://ar5iv.labs.arxiv.org/html/2103.12340)
- WormSwin built its training set by cutting C. elegans out of annotated real frames (CSB-1 dataset) and placing them randomly on backgrounds, and reports correct outlines in overlapping/occluded configurations — [WormSwin (PMC)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10328995/); data at [Zenodo 7456803](https://zenodo.org/records/7456803) (numbers not verified, full text blocked)
- Ultralytics train arguments: `copy_paste` default 0 (range 0–1), `copy_paste_mode` default `flip` (options `flip`, `mixup`), supported for detect/segment/obb, "requires polygon labels"; `mixup`, `cutmix` default 0, `mosaic` default 1 — [Ultralytics train docs](https://docs.ultralytics.com/modes/train/)

### Inferences
- Concrete plan that fits the bar (≈1.5–2 days, no new hand labels): from the train frames of split v1 only, cut every non-crowd bee mask (we have polygons) and paste copies, rotated and slightly scaled, *partly on top of* existing bees (e.g. 30–90 % overlap with a target bee). Update the target bee's label to its remaining visible mask and drop it if visible area falls below a threshold (Simple Copy-Paste rule). This creates exactly the "bee on top, bee underneath partly visible" examples the greyed crowds withheld. Keep pasted bees off greyed crowd regions so ignore areas stay consistent. Train on Kaggle T4, select on 2123 val only.
- Label preservation (lecture S.270): pasting must happen inside the train set only, online or as a versioned offline train copy, never in val/test; ROI membership is not affected because labels are masks, not stay labels.
- The built-in Ultralytics `copy_paste` (flip mode) is, as far as I know from the source code, designed to paste flipped copies only where they do not overlap existing instances (an IoA < 0.30 check) — unverified in this pass; if true it will not produce occlusion examples, so it is not a substitute for the custom script. Worth a 10-minute look at `ultralytics/data/augment.py` before deciding.
- Expected ceiling: the paste trick can only teach detection of the *visible remainder* of a partly covered bee. A bee that is 100 % covered stays undetectable; so the measurable target is the share of the 73 % "normal mask on top" losses where some part of the lower bee is still visible. That share is unknown and should be counted on val overlays first (≈1 h, no new labels: inspect existing track-death crops).
- Realism risk: pasted bees lack the real shadow and body-tilt cues of a bee climbing over another; synthetic overlaps may also teach the model to fire on texture seams. A val check with bootstrap CIs on crowded vs sparse subgroups is required, and the Level-3 stay score (not only mask AP) is the deciding metric.

### Gaps
- No paper found that reports copy-paste gains specifically for overlapping same-class insects; WormSwin numbers could not be verified.
- Unverified: exact Ultralytics CopyPaste overlap rule (IoA threshold) in version 8.4.
- No source on how much synthetic-overlap data a 40-frame regime needs or tolerates before hurting real-frame precision.

## Q5. Detection-level count/occupancy reasoning: predicting the number of objects in a blob (density counting, multi-object blob classifiers in insect tracking)

### Takeaway
The insect-tracking precedent (anTraX for dense ants) deliberately does not split multi-animal blobs: it keeps them as group nodes in a tracklet graph and propagates identities through them with temporal/topological rules. For us a per-blob count head would fail on the main case anyway, because the hidden bee leaves no size cue (normal-size mask of the top bee in 73 % of losses). The occupancy reasoning therefore belongs in the tracker ("a bee went under here and has not come out"), not in the detector.

### Cited Findings
- anTraX segments frames into background and ant-containing blobs, keeps blobs of one or several ants, and "takes a conservative approach and leaves those cases unsegmented to avoid segmentation errors"; single-ant tracklets are classified by a CNN and identities of unclassifiable (group) tracklets are inferred in the tracklet graph by temporal, spatial and topological propagation rules; propagation lowers assignment error compared with the no-propagation step — [Gal, Saragosti & Kronauer, eLife 2020](https://elifesciences.org/articles/58145) (via search summary; full text fetch failed, numbers not verified)
- anTraX was built for the clonal raider ant, hard to track "due to their small size and tendency to form dense aggregates"; a reviewer asked whether a group track's position is just the centroid of the multi-animal blob — [anTraX peer reviews, eLife](https://elifesciences.org/articles/58145/peer-reviews)
- TRex (up to ~256 individuals at 60 Hz, visual identification of up to ~100 unmarked animals) names the core problem: when individuals occlude one another for too long "there is no way to know who is whom once they re-emerge"; its visual identity is used to detect and correct tracking mistakes — [Walter & Couzin, eLife 2021](https://elifesciences.org/articles/64000) (via search summary; blob-splitting details not retrieved)
- Bozek et al. treat each contiguous predicted region as one bee and discard regions outside 100–6,000 px; labels were drawn as central shapes kept non-adjacent so touching bees form separate regions — [Bozek et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/1712.08324)

### Inferences
- A count-per-blob or area-based "two bees here" classifier can only flag the 15 % merged-mask cases; it cannot see the 73 % cases. Area thresholds are also what our 2-means splitting implicitly used, which already failed.
- The anTraX idea transfers directly as a *tracking* rule that complements detection: when a track dies next to another track's mask (within ~1 bee length, within 1 s), mark it "under neighbour" (occupancy count of that mask = 2) instead of ending it, carry it along with the occluder, and re-assign at re-emergence using our identity net (AUC 0.98). This is cheap (post-processing on existing tracks, CPU, ~1–2 days) and uses the strength we have (appearance at re-emergence) where it matters. It belongs in the tracking notes, but it is the logical answer to "occupancy reasoning".
- Bozek's design choice (label central shapes, keep them non-adjacent) is a detection-level way to stop masks of touching bees merging; it would change the label policy (new version) and needs relabelling, so it exceeds the 1-h budget.

### Gaps
- Could not retrieve anTraX quantitative coverage/error numbers or the share of time ants spend in group blobs (eLife page blocked automated fetch).
- Did not find a density-counting (counting-by-density) paper evaluated on per-blob counts of touching insects; general crowd-counting literature was not covered in this pass.
- No source found that combines a detector with explicit "hidden-under" occupancy states for identical animals and reports tracking gains.
