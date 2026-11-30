# Models – every detector we tried, how, where and why (as of 23.11.2026; detector selection closed 21.11., decision 82)

One place for all bee detectors of the project: what each one is, how it was trained (or not), where it ran, how much GPU time it cost, why it exists, and what came out. Decisions behind it: 51 (baseline), 54–56 (training setup, M1), 61–63 (learning curve, detector v1), 64 (comparison side track), 70–71 (external data, zero-shot). Numbers: val only (2123, 12 frames, 740 bees, labels v1.2), positive class = bee; the test set is untouched until the one-time test (decision 66). Full tables: [comparison_val.md](../../reports/detector/comparison/comparison_val.md), run log [runs.csv](../../reports/detector/runs.csv).

## The product model
**Detector v1 = `y26s_l12_n40_s0`**: YOLO26s-seg (11.4 M parameters), fine-tuned on 40 hand-labelled train frames, seed 0 (decision 63). Val AP50 0.984 [0.980, 0.989], F1 0.957, board-count |error| median 2; 0.102 s/frame on the Mac CPU (p50, batch 1, interleaved with the other candidates on 52 train + val frames, section 6; 0.076 s when run alone over the video of seq 063 in `scripts/31_detect_video.py`). Nothing tried since beats it beyond the seed spread (section 4).

## 0. How the technologies work (read this first)

What each kind of model *is*, how it turns a frame into bee masks, and why that matters for 40-px bees. Each block ends with a **Sprechsatz** (German, two sentences for the Q&A). Sources: the pinned Ultralytics 8.4.208 source (`ultralytics/cfg/models/26/yolo26-seg.yaml`, `nn/modules/head.py`, `nn/modules/block.py`, `utils/loss.py`), the [YOLO26 docs](https://docs.ultralytics.com/models/yolo26/) (paper: arXiv 2606.03748), and the papers named per block. Checked 24.11.2026.

### 0.1 The task: instance segmentation
- **Detection** = one box + class + confidence per object. **Semantic segmentation** = a class per pixel, but no "which bee". **Instance segmentation** = one mask per object: which pixels belong to *this* bee. We need instances (one centroid per bee, policy rule 2) and chose masks (decision 5); group D in section 5 shows that boxes would have given the same on-board decision for all 3,877 hand-labelled bees.
- **Confidence** = the model's score that a candidate is a bee (0–1). Every metric counts a prediction as right when its mask overlaps the hand mask with **IoU** (intersection over union) ≥ 0.5. **AP50** = area under the precision–recall curve over all confidence thresholds at IoU 0.5 (S.263–264); **AP50:95** averages IoU 0.50–0.95, i.e. how exact the outline is; **F1** = harmonic mean of precision and recall at one chosen threshold (the operating point, picked on val).

> **Sprechsatz:** Wir brauchen pro Biene eine eigene Maske, nicht nur „Biene ja/nein pro Pixel“, weil wir jede Biene einzeln verfolgen und ihren Schwerpunkt gegen das Brett-Polygon prüfen. Bewertet wird mit AP50: Wie gut trennt die Konfidenz echte Bienen von Fehlalarmen, wenn eine Maske ab 50 % Überlappung als Treffer zählt?

### 0.2 Convolutional networks, feature maps and transfer learning
- A **convolutional neural network (CNN)** slides small learned filters (3 × 3 pixels) over the image; stacked layers turn pixels into **feature maps** that respond to edges, then textures, then parts (stripes, wings), then whole objects. Each stride-2 layer halves the resolution: the maps at **stride 8 / 16 / 32** are called **P3 / P4 / P5**. At our image size (1088 px wide, frames never downscaled) a P3 cell covers 8 × 8 px, so a bee (~38 px long, 22 px wide on the train frames) spans ~5 × 3 cells there; at P5 (32 px) a bee is about one cell. That is why small objects are found mainly on P3.
- **Transfer learning** (S.233–250): the network starts from weights pretrained by Ultralytics on COCO (118 k photos, 80 everyday classes). The filters for edges, textures and shapes are general; fine-tuning only has to teach "this yellow-brown striped blob is a bee". With ~79 bees per train frame, the 40 frames hold 3,154 labelled bees, which is why the learning curve is flat from 10 frames on (section 4).

> **Sprechsatz:** Das Netz lernt Filter, die von Kanten über Texturen bis zu ganzen Bienen reagieren; vortrainiert auf Alltagsfotos muss es nur noch „Biene“ dazulernen. Deshalb reichen 10–40 Bilder: jedes Bild enthält rund 60 Bienen.

### 0.3 YOLO-seg: one pass, all bees, one mask each (detector v1 = YOLO26s-seg)
**YOLO** ("you only look once") is a **one-stage** detector: a single forward pass predicts all objects at once, instead of first proposing regions and then classifying each (two-stage, e.g. Mask R-CNN). Three parts:

| part | what it does | in YOLO26s-seg (`yolo26-seg.yaml`, scale s) |
|---|---|---|
| **backbone** | turns the image into feature maps P3–P5 | stride-2 convolutions + **C3k2** blocks (cross-stage-partial blocks: half the channels skip the block, which saves compute); **SPPF** (pooling at several window sizes = context of different sizes); **C2PSA** (a self-attention block on P5: every position can look at every other) |
| **neck** | mixes coarse "what" with fine "where" | FPN + PAN: P5 is upsampled and concatenated with P4, then P3 (top-down), and back down again (bottom-up), so the fine P3 map also knows the context |
| **head** (`Segment26`) | per grid cell on P3, P4, P5: class score, box, **32 mask coefficients** | anchor-free: each cell predicts the distances from its centre to the four box sides directly |
| **prototype branch** (`Proto26`) | 32 **prototype masks** for the whole image at stride 4 (a bee ≈ 10 cells long) | fuses P3–P5 before making the prototypes |

**How a mask is made (the YOLACT idea, Bolya et al. 2019, ICCV):** the prototypes are 32 image-wide "basis patterns" (e.g. "bright blob", "left edge of an object"). Each detected bee carries 32 coefficients; its mask = the pixels where Σ coefficient × prototype > 0 (sigmoid > 0.5, `ops.process_mask`), cropped to its box and scaled up to full resolution (`retina_masks`). So masks cost one shared branch plus a weighted sum per bee, not a separate network per bee; the upscaling of ~60 masks is the ~35 ms per frame in section 6.

**Candidates and NMS:** several neighbouring cells usually predict the same bee. **Non-maximum suppression (NMS)** keeps the highest-confidence box and drops overlapping ones above a box IoU (ours 0.7). YOLO26 trains two heads together: a **one-to-many** head (several cells per bee in training, needs NMS) and a **one-to-one** head (exactly one cell per bee, "end-to-end", no NMS). We use one-to-many + NMS 0.7: on V1 the NMS-free head and looser NMS produced duplicates that broke tracks (section "Predict settings"; mostly tracked 0.31–0.38 vs. 0.44).

**YOLO26 vs. YOLO11 vs. YOLOv8** (all three tested, section 4):

| | YOLOv8 (2023) | YOLO11 (2024) | YOLO26 (Jan 2026) |
|---|---|---|---|
| backbone blocks | C2f | C3k2 + C2PSA attention | C3k2 + C2PSA (same family as 11) |
| box regression | DFL (box side as a distribution over 16 bins) | DFL | **DFL removed** (direct regression, simpler head) |
| post-processing | NMS | NMS | NMS or **NMS-free** one-to-one head |
| training | SGD/AdamW | SGD/AdamW | adds **MuSGD** (Muon + SGD optimizer), **Progressive Loss**, **STAL** (small-target-aware label assignment) |

On our data all three are tied (differences inside the seed spread). The YOLO26 changes target speed on CPUs/edge devices and small objects in general; at 40 frames and ~40-px bees they do not show up. **Sizes n / s / m** are the same graph scaled in depth and width (n 3.1 M, s 11.5 M, m 27.1 M parameters; 10.5 / 37.4 / 132.5 GFLOPs): s is the smallest size without a tendency to miss bees.

**Training recipe, why each setting** (section 2): image size 1088 (bees are already small: downscaling would shrink them below what P3 resolves); AdamW with lr 0.001 (Ultralytics' small-dataset recipe, adapts the step size per weight); **mosaic** (four images glued into one: more bee contexts per step; it was set to switch off for the last 10 of 300 epochs, but every fine-tuning run stopped early before that point, so it stayed on to the end), horizontal flips, colour (HSV), scale, translate = label-preserving augmentation (S.270; switching it off cost −0.02 AP50:95); early stop after 100 epochs without gain; batch 4 with nbs 4 so every batch is an optimizer step; seeds 0 and 1 (S.44).

> **Sprechsatz:** YOLO schaut das Bild einmal an: ein Rückgrat macht Merkmalskarten, ein Kopf sagt pro Rasterzelle „Biene, Box, 32 Mischgewichte“, und die Maske jeder Biene ist eine gewichtete Summe von 32 gemeinsamen Grundmustern. Ob YOLOv8, 11 oder 26 – bei uns gleich gut; wir nehmen 26s, weil es keinen Nachteil hat und die ganze Datenlinie daran hängt.

### 0.4 Zero-shot models: what a model can do without our labels
- **YOLOE-26s** (Wang et al. 2025, "YOLOE: Real-Time Seeing Anything", ICCV 2025): a YOLO whose class head is replaced by a comparison with **text embeddings**: the prompt "bee" is turned into a vector by a text encoder, refined by a small re-parameterisable network (**RepRTA**, folded into the weights after training, so no extra cost), and every grid cell is scored by its similarity to that vector. It knows "bee" from web photos (one large bee, side view), not 40-px bees from above in crowds: AP50 0.225, below the baseline.
- **SAM 2.1** (Ravi et al. 2024, Meta, "SAM 2: Segment Anything in Images and Videos"): a **promptable** segmenter: a large transformer image encoder computes the image once, a prompt encoder takes points or a box, and a light mask decoder returns the mask for *that* prompt; a streaming memory carries objects through video. It does not decide *what* is a bee, only *where the object under the prompt ends*. We use it as a **tool**: SAM 2.1 Small in X-AnyLabeling while labelling, SAM 2.1-b to turn the external v6 boxes into masks (median IoU 0.879 against our hand masks, chosen over SAM 3 by that measurement).
- **SAM 3** (Meta 2025, "SAM 3: Segment Anything with Concepts", arXiv 2511.16719): **promptable concept segmentation**: a short noun phrase ("bee") or example crops → masks *and* identities for *all* matching instances. An image-level detector and a memory-based video tracker share one backbone; a **presence head** first decides whether the concept is in the image at all, then localises. Trained on a data engine with 4 M unique concept labels. ~848 M parameters (75× detector v1): AP50 0.958 at its native 1008 px, sharper outlines than v1 (AP50:95 +0.04), but finds fewer bees and needs 1.6 s per frame.

> **Sprechsatz:** Foundation-Modelle wie SAM 3 finden „bee“ ohne ein einziges Label von uns schon erstaunlich gut, aber ein kleines Modell mit 40 eigenen Bildern ist besser und 20-mal schneller – bessere Daten schlagen den größeren Algorithmus (S.83–84). SAM nutzen wir deshalb als Werkzeug beim Labeln, nicht als Detektor.

### 0.5 The non-learning baseline
Background subtraction (S.30): the per-pixel median of 60 frames of the same sequence is the empty board (moving bees vanish in the median); pixels clearly brighter and more yellow than that background are foreground; connected blobs are split at their necks (watershed) and by size into bee-sized pieces. Details, variants and failure analysis: [baseline_design.md](../../reports/detector/baseline/baseline_design.md). It cannot see a bee that sits still for the whole sequence (it becomes background) and cannot split touching bees reliably: AP50 0.642 vs. 0.984.

> **Sprechsatz:** Ohne Lernen: Hintergrund als Median über die Sequenz, alles Hellere und Gelbere ist Biene. Das schafft AP50 0,64 – sitzende Bienen verschwinden im Hintergrund, und aneinanderklebende Bienen werden ein Klumpen.

## 1. Three kinds of models
| kind | what it means | models |
|---|---|---|
| **no learning** | hand-built image processing, no training data (lecture S.30: a simple baseline first) | baseline (background subtraction + blob filter) |
| **fine-tuned** (transfer learning, S.233–250) | start from Ultralytics' weights pretrained on COCO (general objects), then train on our hand-labelled frames | all YOLO models: YOLO26n/s/m-seg, YOLO11s-seg, YOLOv8s-seg, the crowd / augmentation variants; from 17.11. the same models after an extra pretraining stage on external data |
| **zero-shot** | a large pretrained model used as is, told only the word "bee"; none of our labels | YOLOE-26s (open-vocabulary YOLO), SAM 3 |
| *tool, not a detector* | SAM 2.1-b turns external boxes into masks (box prompts) | SAM 2.1-b (chosen over SAM 3 by measurement, section 5) |

## 2. The shared training recipe (decision 54, unchanged for every fine-tuned run)
Ultralytics 8.4.208 (pinned), image size 1088 (frames are never downscaled), batch 4 with nbs 4, AdamW lr 0.001, up to 300 epochs with early stop after 100 without gain, mosaic 0.5 (`close_mosaic` 10 never took effect: it counts from the planned epoch 300 and every fine-tuning run stopped early, v1 after 207 epochs, `reports/detector/runs.csv`), horizontal flips, HSV, scale and translate augmentation, mask_ratio 4, seeds 0 and 1 (S.44). Crowd regions are greyed out in the training images (decision 41); `best.pt` is picked by Ultralytics' own val metric, every reported number comes from our scorer on the Mac (`scripts/24_predict.py` → `scripts/22_eval_masks.py`, ignore regions for crowds/unsure bees, bootstrap intervals over frames). A variant changes exactly one thing against this recipe.

## 3. Where it ran: Kaggle sessions and GPU time
All training ran on Kaggle (private notebook, Tesla T4, train + val data only, decision 34); everything else (prediction, scoring, zero-shot, SAM masks, tracking) on the Mac.

| session | date | notebook | runs | T4 training time | why |
|---|---|---|---|---|---|
| 0 | Phase 0 | `kaggle_smoke_test.ipynb` | – | minutes | setup check (GPU, data access) |
| 1 | 10.–11.11. | `train_yolo26seg.ipynb` | 4: YOLO26s grey / crowd class × 2 seeds, 10 frames, labels v1.1 | 63 min | model **M1** for the round-2 pre-labels; grey vs. crowd class (decision 56) |
| 2 | 16.11. | `train_yolo26seg.ipynb` | 6: YOLO26s, 10 / 20 / 40 frames × 2 seeds, labels v1.2 | 142 min | **learning curve** (does more labelling help?) → detector v1 |
| 3 | 16.–17.11. | `compare_detectors.ipynb` groups A, B | 14: 7 variants × 2 seeds, 40 frames | 339 min | **comparison side track** (decision 64): architecture, size, crowd handling, augmentation |
| 4 | from 17.11. | `external_pretrain.ipynb` groups C, D, one model per run (`ONLY`) | 8: C 26s (pretrain + 2 fine-tunes), D 26s (pretrain + 2 fine-tunes + 2 box baselines) | 119 min (C 26s 73, D 26s 46); the rest (est. C ≈ 3.7 h, D ≈ 4.5 h) not run so far | **external data** (decisions 70–71); run step by step within the Kaggle quota (30 h / week) |

Training time = the sum of `train_minutes` in the runs' `run_info.json` (session wall time is a bit longer: install, data copy).

## 4. Every model, its configuration and its result (val, mean of 2 seeds where trained twice)
| model | kind | config (one change vs. the recipe) | train frames | params (M) | AP50 | F1 | AP50:95 | why we ran it | verdict |
|---|---|---|---|---|---|---|---|---|---|
| baseline | no learning | background median + Lab difference + blob split, tuned on 10 train frames ([design](../../reports/detector/baseline/baseline_design.md)) | 0 | – | 0.642 | 0.766 | 0.236 | reference every learned model must beat (S.30) | far below every trained model |
| YOLO26s M1 (grey / crowd class) | fine-tuned | 10 frames, labels v1.1; crowds greyed vs. crowd as 2nd class | 10 | 11.4 | 0.969 / 0.957 | 0.947 / 0.931 | – | pre-labels for round 2 (S.46: model labels only in train, corrected by hand) | grey kept (decision 56); scores on v1.1 labels, archived |
| YOLO26s, 10 / 20 / 40 frames | fine-tuned | nested train subsets of the same frames | 10 / 20 / 40 | 11.4 | 0.969 / 0.975 / **0.981** | 0.948 / 0.957 / 0.958 | 0.648 / 0.641 / 0.642 | learning curve: is another labelling round worth it? | +0.01 AP50 from 10 → 40 frames, outlines flat → no round 3; n40 seed 0 = **detector v1** |
| YOLOv8s-seg | fine-tuned | older architecture | 40 | 11.8 | 0.976 | 0.947 | 0.636 | "why YOLO26?" (Q&A) | no difference beyond seed spread |
| YOLO11s-seg | fine-tuned | previous architecture | 40 | 10.1 | 0.978 | 0.958 | 0.626 | "why YOLO26?" | no difference |
| YOLO26n-seg | fine-tuned | smaller model | 40 | 3.1 | 0.981 | 0.951 | 0.638 | is s the right size? | no difference (3.7× fewer parameters) |
| YOLO26m-seg | fine-tuned | larger model | 40 | 27.0 | 0.981 | 0.957 | 0.643 | is s the right size? | no difference |
| YOLO26s crowd class | fine-tuned | crowds labelled as a 2nd class instead of greyed out | 40 | 11.4 | 0.980 | 0.950 | 0.648 | proof for greying (decision 64) | no difference at Level 1 (crowds are ignore regions there) |
| YOLO26s crowds not marked | fine-tuned | crowd pixels left as plain background | 40 | 11.4 | 0.980 | 0.954 | 0.627 | proof for greying | no difference at Level 1 |
| YOLO26s no augmentation | fine-tuned | mosaic, flips, HSV, scale, translate off | 40 | 11.4 | 0.978 | 0.960 | 0.622 | does the small-data recipe help? | **worse outlines** (AP50:95 −0.02, both seeds): augmentation stays |
| YOLO26s + v6 pretrain | fine-tuned | stage 1: 3 epochs on Sledevič v6 (SAM 2.1-b masks), then the v1 recipe | 40 (+ 6,644 external) | 11.4 | 0.982 | 0.961 | 0.648 | does public bee data help? (decision 70) | no difference beyond seed spread; costs 2.4× the training time (51 vs. 21 min) |
| YOLO26s v6 only (stage 1) | trained on other data | 3 epochs on Sledevič v6, none of our labels | 0 (+ 6,644 external) | 11.4 | 0.911 | 0.878 | 0.564 | how far does public data alone get? | misses 16 % of our bees; below 10 own frames and below SAM 3 zero-shot |
| YOLO26s box model (detect) | fine-tuned | box-only, our n40 as boxes; scored against the labels as boxes (box IoU) | 40 | 9.9 | 0.973 ¹ | 0.950 ¹ | 0.634 ¹ | can boxes replace masks? (decision 71) | finds bees as well as v1's own boxes (0.976 / 0.969 ¹), draws tighter boxes (+0.03) |
| YOLO26s box + v6 pretrain | fine-tuned | stage 1 on the original v6 boxes, then the box model | 40 (+ 6,644 external) | 9.9 | 0.979 ¹ | 0.954 ¹ | 0.653 ¹ | external data without any model-made labels | no difference in finding bees; boxes +0.02 tighter, inside the seed spread |
| YOLO26s box, v6 only (stage 1) | trained on other data | 3 epochs on the v6 boxes, none of our labels | 0 (+ 6,644 external) | 9.9 | 0.956 ¹ | 0.911 ¹ | 0.581 ¹ | public data alone, as boxes | below 10 own frames |
| YOLOE-26s | zero-shot | text prompt "bee", no training | 0 | 15.3 | 0.225 | 0.404 | 0.139 | can an open-vocabulary YOLO skip labelling? | no: below the baseline |
| SAM 3, 644 px | zero-shot | text prompt "bee", Ultralytics' default size | 0 | ~848 | 0.937 | 0.932 | 0.620 | can a foundation model skip labelling? | close, below v1 |
| SAM 3, 1008 px (native) | zero-shot | text prompt "bee", native size | 0 | ~848 | 0.958 | 0.938 | **0.688** | same, at its native resolution | finds fewer bees than v1 (AP50 −0.025), **sharper outlines** (+0.040), 20× slower (1.6 s/frame) |
| human re-label | reference | 2 val frames labelled twice, blind | – | – | – | 0.968 | – | annotator variability (S.206–212) | v1 is within ~0.01 F1 of it |

¹ Box models: scored against our labels as boxes (`v1.2_round12_img2_boxes`, box IoU), so compare them only with v1's own boxes scored the same way (`24_predict.py --as-boxes`): AP50 0.976 / 0.969, F1 0.951 / 0.955, AP50:95 0.594 / 0.609 (seeds 0 / 1). Box IoU and mask IoU are different measures; the numbers are not comparable to the mask rows.

Rule for every comparison: paired difference to v1 of the same seed on the same resampled frames; a difference counts only if its interval excludes 0 in both seeds and it is larger than v1's own seed spread (S.44). Per-run reports: `reports/detector/<model>/eval/`; charts: `reports/detector/comparison/`: `scoreboard_f1_val.png` and `labels_vs_ap50_val.png` (easy read, for the slides), `all_models_table_val.png` (every metric), `all_models_val.png` (intervals), `comparison_val.png` (paired differences to v1). The selection story in one figure: `selection_path_val.png`; cost: `reports/detector/speed/accuracy_vs_speed.png` (`scripts/39_detector_story.py`). Slide candidates in one bee look (English, no titles; `--visuals`): `reports/slides/` = `selection_path_hex`, `duel_labels_vs_sam3`, `all_models_tied`, `cost_per_frame`, `pipeline`.

## 5. External data (session 4, decisions 70–71; done, no gain)
**Question:** does a detector improve if it first learns "what a bee looks like" from another public dataset, then is fine-tuned on our 40 frames with the unchanged recipe?
- **Data:** Sledevič & Matuzevičius (2024) v6, CC BY 4.0: 6,644 frames with 54,814 hand-checked bee boxes, other hives and cameras (train only, never val/test). Built by `scripts/38_external_data.py` into `data/archive/converted/external_v6/`.
- **Stage 1** pretrain 3 epochs on all frames (fixed budget, ~5,000 steps) → **stage 2** fine-tune on our n40 with the v1 recipe, seeds 0 and 1.
- **Group C (masks):** v6 boxes → masks by SAM 2.1-b (box prompts). Chosen by measurement: prompted with the boxes of our hand-labelled val bees, SAM 2.1-b masks match the hand masks with median IoU 0.879 (SAM 3: 0.828). Compared with the seg runs above.
- **Group D (boxes):** the original v6 boxes, box-only detect models, each with its own baseline on our n40 as boxes. Valid for the pipeline because box centre and mask centroid differ by ≤ 5.6 px on all 3,877 hand-labelled bees and never change the on-board decision. No model-made labels at all.
- **Models, in priority order** (T4 hours C / D, rescaled 18.11. with the measured C 26s run): YOLO26s **1.2 (measured)** / ~1.5 · YOLO26n ~0.9 / ~1.0 · YOLO26m ~1.5 / ~1.9 · YOLO11s ~0.7 / ~0.9 · YOLOv8s ~0.6 / ~0.7. Run: C 26s and D 26s (18.11.); neither gained, so the rest was not run (decision 82).
- **Result C 26s (18.11.):** AP50 0.982 / 0.982, F1 0.960 / 0.963, AP50:95 0.653 / 0.643 (seeds 0 / 1); paired to v1: AP50 −0.002 [−0.006, +0.008] / +0.005 [−0.002, +0.015], AP50:95 +0.005 / +0.006, every interval includes 0 → no claim. Stage 1 alone (no labels of ours): AP50 0.911, F1 0.878. Reports `reports/detector/yolo26/eval/external/`.
- **Result D 26s (18.11.):** see the box rows in section 4 and `reports/detector/yolo26/eval/boxes/`. Finding bees: no difference between v1's boxes, the box model and the box model with v6 (all AP50 intervals include 0). Only box tightness differs, which the pipeline does not use (centroid within 5.6 px of the mask centroid).
- **Why these:** 26s = the product model; 26n / 26m = does model size matter once there is more data (small models often gain most; m was no better on 40 frames); 11s / 8s = does external data change the architecture ranking (YOLOv8 is what Sledevič used).

## 6. The choice: why YOLO26s-seg (and not 26n, 11s, a box model or SAM 3)
Finding bees is tied, so the choice needs a rule that does not depend on "it was first". The rule, in order (each step only breaks ties left by the one before):
1. **Masks, for scope and the freeze (decision 89; first argued as a technical requirement, refuted).** The on-board rule is written as "centroid of the visible mask inside the ROI" (`config/roi.json`, stay protocol v1, both frozen), and the registered topic is an instance-segmentation detector (decision 5). The technical reason given first, a mask centroid being more stable than a box centre, does not hold: box centre and mask centroid differ by ≤ 5.6 px and change 0 of 3,877 on-board decisions (§3, group D; val: median 1.1 px, p99 3.7 px), a box model finds bees as well (§4), and neighbouring val boxes overlap at most IoU 0.24, below ByteTrack's match gate. → segmentation models, because switching after the freeze (decision 82) would redo the cache, the τ fit and every Level-3 number with no gain to expect; box models are the recommendation for a new hive (cheaper labels, ~35 ms less per frame; Discussion slide).
2. **No measured loss in finding bees** (paired to v1, same seed, S.44; `comparison_val.md`, verdict table with F1 and recall). Out: **crowd class** (recall −0.035 / −0.014, both intervals exclude 0, larger than v1's seed spread 0.009: it misses bees *outside* crowds; greying stays, decision 41), **no augmentation** (outlines −0.02). Tendency, not a claim: **YOLO26n** has lower F1 in both seeds (−0.005 [−0.011, +0.001] / −0.008 [−0.016, +0.000]); missed bees are exactly what fragments tracks, our main error.
3. **The stakeholder metric (S.44: evaluate the system, not the model):** stay accuracy on V1/V2 (Level 3). V1 is clicked (20.11.); v1 vs. YOLO26n through the same tracker stays an optional check (decision 82), not run: tracking, not detection, limits the stays (STATUS, Level 3 on V1).
4. **Cost**, measured (`reports/detector/speed/speed.md`, `scripts/39_detector_story.py`; Mac M4 Pro CPU, batch 1, 156 frames per model, p50 / p90 / p99):

| model | params (M) | p50 s | p90 s | p99 s | network / masks ms | CPU h for our 48 min | CPU h per 12-h day at 59.94 fps |
|---|---|---|---|---|---|---|---|
| YOLO26n-seg | 3.1 | 0.077 | 0.092 | 0.109 | 37 / 39 | 3.7 | 56 |
| **YOLO26s-seg (v1)** | 11.4 | 0.102 | 0.119 | 0.223 | 68 / 33 | 4.9 | 74 |
| YOLO26m-seg | 27.0 | 0.176 | 0.195 | 0.206 | 143 / 31 | 8.5 | 127 |
| YOLO11s-seg | 10.1 | 0.103 | 0.118 | 0.129 | 63 / 38 | 4.9 | 74 |
| YOLOv8s-seg | 11.8 | 0.113 | 0.130 | 0.163 | 62 / 48 | 5.4 | 81 |

   The network of 26n is 1.9× faster than 26s, but the full-resolution masks for ~60 bees cost ~35 ms for every model, so the whole frame is only **1.3× faster**. For this project (48 min of video, offline) that is 3.7 vs. 4.9 CPU hours, both overnight: **speed does not decide here.** For a beekeeper (continuous video) no candidate runs in real time on a CPU (59.94 fps needs 17 ms per frame); the levers are fewer frames per second, a GPU or cheaper masks, not 26n over 26s (Discussion, scalability S.60). 26m costs 1.7× for nothing.

**Result:** YOLO26s-seg = detector v1 stays: it meets 1 and 2 with no tendency to miss bees, costs the same as YOLO11s, and 26n's 1.3× is not worth a measured-but-unclaimed F1 drop in the pipeline that loses bees in crowds. **YOLO11s is a true tie** (F1 +0.001 / −0.001, same speed): we keep 26s because switching needs evidence and none exists (and 26s is the model with the whole lineage: pre-labels, learning curve, detection cache). **Closed 21.11. (decision 82): detector v1 is frozen as the detector.** Optional, in the tracking work: if 26n tracks as well as 26s on V1, 26n becomes the beekeeper recommendation (Discussion); skipped, v1 stays.

**Edge / live (Discussion, not a use case here):** the beekeeper needs the lingering share per 5 min or per day, so offline or near-real-time processing is enough; the edge argument is privacy and bandwidth (stays counted at the hive, only numbers leave it). Live at 59.94 fps means 17 ms per frame for detection + tracking; v1 needs ~100 ms on the Mac CPU, ~35 ms of it for the masks, so no candidate runs live on a CPU. Levers for whoever builds it: (1) a **box model** instead of masks (box centre within 5.6 px of the mask centroid, on-board decision never differs, decision 71; box models find bees as well, group D), which removes the mask cost; (2) **YOLO26n on an accelerator** (e.g. TensorRT), where the network becomes the main cost again and the smaller model pays off; (3) fewer frames per second, risky because tracking already fragments at full rate. Not measured on any device: no edge fps is claimed.

**SAM 3:** zero-shot F1 0.938. Fine-tuning would be possible (Meta's repo has training code; ≥ 16 GB GPU, multi-GPU recommended; not in Ultralytics), but the **gain is capped**: v1 is at 0.958, the human re-label at 0.968, so at most ~0.01 is left, smaller than our val set can resolve (intervals ±0.01). Plus ~15–20× slower per frame (1.6 s on the Mac GPU vs. 0.08–0.10 s for v1 on the CPU) and 75× the parameters.

## 7. Considered, not run (and why)
- **SAM 3 fine-tuned:** possible in principle (Meta's own training code, not Ultralytics; a 16 GB T4 is the stated minimum for an 848 M-parameter model), but not worth it: at most ~0.01 F1 left to the human re-label (section 6). The zero-shot result already makes the point (foundation model close, small fine-tuned model better and 20× faster).
- **RF-DETR-Seg** (transformer, Apache-2.0, outside Ultralytics): only if GPU time is left after session 4 (decision 71).
- **YOLO26l / x:** m (27 M) was no better than s (11 M) on our data; larger is unlikely to help.
- **Mask R-CNN, YOLOv9-seg:** older designs; no question of ours that they would answer better than the runs above.

## 8. What it means for the project
Detection is saturated: every fine-tuned model lies within ~0.01 AP50 of the others and within ~0.01 F1 of the human re-label, already with 10–40 labelled frames. Better data beat a fancier algorithm (S.83–84): 10 hand-labelled frames (0.969) beat every zero-shot model and a model trained on 6,644 frames of other hives (0.911); adding those 6,644 frames before our 40 changed nothing measurable. The remaining errors of the system come from tracking (fragmented stays), so further detector work only counts if it improves the Level-3 stay metrics ([evaluation plan](evaluation_plan.md), metric priorities in [open questions](../open-questions.md)).

## Predict settings checked on V1 (Level 3, 22.11.)

The detection cache uses YOLO26's one-to-many head with box NMS at IoU 0.7 (`nms=None` in Ultralytics 8.4.208). Re-detected V1 (seq 063) with NMS 0.8, NMS 0.9 and the NMS-free one-to-one head (`scripts/31_detect_video.py --iou / --nms-free`, cached outside `data/`): mostly tracked without over-merging for the two best tracking pipelines 0.38 / 0.41 (NMS 0.8), 0.29 / 0.31 (0.9), 0.38 / 0.31 (NMS-free) vs. **0.44 / 0.47 with the cached 0.7**. Looser NMS adds duplicates of the same bee, and the trackers break on them. The predict settings stay as cached.
