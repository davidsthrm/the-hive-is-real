# Non-learning baseline – design, variants and failure analysis (10.11.2026)

How the baseline in `scripts/23_baseline.py` was built, why it has exactly these settings, where it fails, and what its number means next to the detector. Decision 51; lecture S.30 ("a simple solution, heuristic or baseline is always the first step"). Numbers only; overlay images stayed local and were deleted.

## Where the numbers come from
- **Tuning:** a prototype (scratch code, not kept) tried about 30 variants on the **10 train frames** of 2123 (682 bees, 50 ignore regions). Matching: greedy at IoU ≥ 0.5, detections lying ≥ 50 % in a crowd/unsure region ignored; its AP50 agreed with pycocotools to three decimals. No val, test or 2125 data was used.
- **Frozen setting:** ported into `scripts/23_baseline.py`; the port reproduces the prototype's train result exactly (529 right / 148 false alarms / 153 missed, AP50 0.688) when scored with `scripts/22_eval_masks.py`.
- **Validation:** val (12 frames, 740 bees) was scored once with the frozen setting: first scored on the v1.1 labels ([eval/archive_v1.1/baseline_val.md](../../archive/detector/v1.1/baseline/baseline_val.md), [naive](../../archive/detector/v1.1/baseline/baseline_naive_val.md); the numbers below), re-scored on the current v1.2 labels (AP50 0.642 / 0.010, differences ≤ 0.003): [eval/baseline_l12_val.md](eval/baseline_l12_val.md), [eval/baseline_naive_l12_val.md](eval/baseline_naive_l12_val.md).
- **Caveat:** variants were compared on 10 frames with one run each. The bootstrap interval of the final setting on train is AP50 0.651–0.731, so differences below about 0.03 between variants are noise.

## The algorithm (tuned variant)
1. **Background per sequence:** per-pixel median of 60 frames spread over the 30 s sequence (every 30th frame), the scored frame left out. Moving bees vanish in the median; board, pole and slow shadows stay.
2. **Difference:** in Lab colour space, `max(L − L_bg, 0) + 2.5 · max(b − b_bg, 0)` = "brighter than the background" plus "more yellow than the background", after a 5 × 5 blur, then smoothed (σ 1.5). Shadows are darker and not yellower, so they drop out. Foreground = difference > 16 inside the board ROI; holes ≤ 150 px filled.
3. **Blobs:** connected components ≥ 200 px. Split each blob twice: (a) at its necks, by a watershed seeded at the local maxima of the distance to the blob edge (window 19 px, height ≥ 4 px); (b) parts still ≥ 1.7 typical bees (1.7 × 600 px) are cut into area / 600 pieces by k-means on pixel positions.
4. **Shape:** each piece is filled to its convex hull, using free pixels only (bee masks are convex: area / bounding-rectangle area has median 0.77).
5. **Confidence:** (area close to 600 px, log-normal width 0.5) × (mean contrast / 64) × (convexity before the hull).

The naive variant is the plain textbook version: grey `|frame − background| > 25`, opening 3 / closing 5, every blob ≥ 200 px is one bee, confidence = mean difference.

## Bee sizes on the train frames (what the size values are based on)
| p5 / p50 / p95 | even (556 bees) | sunny (126 bees) | all |
|---|---|---|---|
| mask area (px) | 406 / 614 / 855 | 484 / 652 / 861 | 415 / 622 / 857 |
| length (px, long side) | 27 / 37 / 44 | 27 / 38 / 44 | 27 / 38 / 44 |
| width (px) | 18 / 21 / 30 | 19 / 23 / 29 | 18 / 22 / 30 |

43.8 % of the bees touch another bee (64.2 % within 2 px); 99.4 % have their centroid on the board.

## Variants tried on train (one change from the final setting unless stated; all detections, no confidence cut)
| variant | right | false alarms | missed | P | R | F1 | AP50 |
|---|---|---|---|---|---|---|---|
| naive: grey difference > 25, 15 background frames, open/close, no ROI, no split | 28 | 237 | 654 | 0.106 | 0.041 | 0.059 | 0.016 |
| naive + ROI, thresholds 12–30, no split (best) | – | – | – | – | ≤ 0.048 | ≤ 0.078 | ≤ 0.024 |
| final pipeline, but grey difference (thr 14) | 269 | 783 | 413 | 0.256 | 0.394 | 0.310 | 0.107 |
| final pipeline, but max-channel colour difference (thr 18) | 297 | 729 | 385 | 0.289 | 0.435 | 0.348 | 0.131 |
| brighter only, no yellow term (thr 8) | 499 | 234 | 183 | 0.681 | 0.732 | 0.705 | 0.662 |
| plus 0.25 × darker (thr 20) | 498 | 156 | 184 | 0.761 | 0.730 | 0.746 | 0.629 |
| **final** | **529** | **148** | **153** | **0.781** | **0.776** | **0.779** | **0.688** |
| no splitting | 208 | 148 | 474 | 0.584 | 0.305 | 0.401 | 0.300 |
| k-means split only | 495 | 152 | 187 | 0.765 | 0.726 | 0.745 | 0.628 |
| watershed split only | 458 | 154 | 224 | 0.748 | 0.672 | 0.708 | 0.631 |
| no convex hull | 505 | 171 | 177 | 0.747 | 0.740 | 0.744 | 0.658 |
| ellipse instead of hull | 528 | 148 | 154 | 0.781 | 0.774 | 0.778 | 0.674 |
| no ROI mask | 530 | 190 | 152 | 0.736 | 0.777 | 0.756 | 0.681 |
| background from 15 / 30 frames | 529 / 525 | 162 / 153 | 153 / 157 | 0.766 / 0.774 | 0.776 / 0.770 | 0.771 / 0.772 | 0.692 / 0.683 |
| background mean instead of median | 512 | 180 | 170 | 0.740 | 0.751 | 0.745 | 0.682 |
| background over 3 neighbouring sequences (90 s) | 542 | 145 | 140 | 0.789 | 0.795 | 0.792 | 0.710 |
| no smoothing of the difference | 506 | 146 | 176 | 0.776 | 0.742 | 0.759 | 0.683 |
| no hole filling | 530 | 149 | 152 | 0.781 | 0.777 | 0.779 | 0.704 |
| with open 3 / close 5 | 520 | 162 | 162 | 0.762 | 0.762 | 0.762 | 0.660 |
| threshold 14 / 18 | 538 / 523 | 170 / 128 | 144 / 159 | 0.760 / 0.803 | 0.789 / 0.767 | 0.774 / 0.785 | 0.678 / 0.712 |
| typical area 560 / 640 px | 539 / 511 | 150 / 151 | 143 / 171 | 0.782 / 0.772 | 0.790 / 0.749 | 0.786 / 0.760 | 0.700 / 0.678 |
| k-means from 1.5 × / 1.9 × | 528 / 514 | 157 / 152 | 154 / 168 | 0.771 / 0.772 | 0.774 / 0.754 | 0.772 / 0.763 | 0.673 / 0.675 |
| minimum area 150 / 250 px | 531 / 525 | 168 / 124 | 151 / 157 | 0.760 / 0.809 | 0.779 / 0.770 | 0.769 / 0.789 | 0.688 / 0.680 |
| pole columns x 80–170 masked out | 521 | 148 | 161 | 0.779 | 0.764 | 0.771 | 0.679 |

Confidence variants (same masks, F1 0.779, only the ranking changes): constant 0.608 · mean difference 0.646 · area closeness 0.671 · area × contrast 0.684 · area × convexity 0.695 · **area × contrast × convexity 0.688**.

Earlier stages (other base settings, same direction): a background from ±5–10 s around the frame is worse than the whole sequence (AP50 0.45–0.54 vs 0.59); the 25th/35th/65th percentile is worse than the median (0.36 / 0.56 / 0.51 vs 0.62); a yellow weight of 2–3 is a plateau, 0 and ≥ 4 are worse.

**What carries the result:** the signed colour feature (grey difference: AP50 0.11 → 0.69) and splitting (recall 0.31 → 0.78; watershed and k-means together beat either alone by about 0.05 AP50). Several neighbours of the final setting are as good within noise (threshold 18, no hole filling, 90 s background); the final setting was not re-tuned to chase them. The 90 s background was left out on purpose: for val and test sequences the neighbours are buffer or other-split videos.

## Results on val (frozen setting, once)
| | AP50 [95 % interval] | AP50:95 | F1 at best threshold | board count error, median |
|---|---|---|---|---|
| naive | 0.010 [0.006, 0.015] | 0.002 | 0.056 | −50.5 of 62 |
| tuned | 0.645 [0.584, 0.704] | 0.237 | 0.767 (P 0.81, R 0.73) | −6.5 of 62 |

Tuned per light phase: sunny AP50 0.639 / F1 0.739, even AP50 0.652 / F1 0.792. Train → val drop (0.688 → 0.645) is the expected optimism of tuning on 10 frames.

## Failure analysis (train, final setting: 153 missed, 148 false alarms)
- **Bees sitting still become background.** 5 of 682 bees look the same in at least half of the other 59 frames of their sequence: 0 of 5 found (8 bees at a looser cut, 0 of 8). Few per frame, but they are exactly the lingering bees. Crowd regions too: only 47 % of `bee_crowd` pixels are foreground, against 73 % of single-bee pixels. (Stillness proxy: mean grey difference inside the mask < 12.)
- **Weak foreground is the largest cause of misses** (66 of 153): dark bees, bees over a background spoiled by other bees, still bees. Small bees suffer most: recall 0.43 below 420 px, 0.86–0.88 above 700 px.
- **Touching bees:** recall 0.81 for isolated bees, 0.76 for bees touching another bee, 0.66 for bees touching a crowd. Misses: 28 merged with a neighbour, 23 over-split, 15 mask leaking onto the board, 21 other. False alarms: 104 of 148 (70 %) lie on real bees (28 blobs over two or more bees, 76 fragments or poor shapes).
- **Shadows (sunny):** with a plain difference 48 % (sunny) and 43 % (even) of the foreground pixels lie off bees; with the colour feature 19 % and 17.5 %. False alarms per frame: 16.0 sunny, 14.5 even.
- **Position in the image:** entrance slit recall 0.48 (21 single bees within 30 px of the top ROI edge; most slit bees are in crowd regions), front edge recall 0.61 (57 bees; bright grass and leaves give 11 false alarms), middle of the board about 1.7 off-bee false alarms per frame. The black pole is no problem (static, recall 0.80 next to it).
- **Masks are coarse:** IoU of the right masks p10 / p50 / p90 = 0.56 / 0.72 / 0.83, hence AP50:95 only 0.24.

## What the baseline means (for the slides)
- **A fair bar for "found the bee at all":** AP50 0.645 is what hand-set rules reach; the detector must beat it on the same val frames (paired difference with `22_eval_masks.py --compare`).
- **Blind to exactly what we measure:** a bee that stays still long enough becomes part of the background. The baseline cannot measure long stays at all, the main reason a learned detector is needed (Discussion).
- **Not the same input:** the baseline uses 60 frames of video (motion over 30 s); the detector sees one frame. The baseline gets motion for free and loses everything that does not move; the detector must recognise a bee from its look alone. So the two numbers compare methods, not models with the same information.
- **Only 2123:** the size values are measured on 2123. For 2125 (only at the one-time test scoring) they are scaled by the bee-length ratio of the annotation policy (decision 52), without looking at 2125 frames.
