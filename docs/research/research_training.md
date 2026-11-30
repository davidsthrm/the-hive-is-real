# Research: training setup for detector v1 (10.11.2026)

Input for the Kaggle training notebook. Web research by a subagent on 10.11.2026, primary sources only (Ultralytics docs, source code at tag `v8.4.208`, release notes, PyPI). The settings below are starting points to be checked on the 2123 validation set. **Applied in decision 54** (`notebooks/train_yolo26seg.ipynb`); confirmed on the installed 8.4.208 by a 2-epoch CPU debug run: the defaults in `default.yaml` match (predict iou 0.5, nbs 64, mask_ratio 4, nms None), `optimizer=AdamW` takes `lr0`, `data.yaml` without `path` resolves next to the yaml, label caches are written next to the labels (hence the notebook trains on a copy), `retina_masks=True` returns 400 × 1080 masks. Kaggle steps: [setup.md § 4](../reference/setup.md); ablations still open: [open-questions.md](../open-questions.md).

URL prefixes: `SRC/` = https://github.com/ultralytics/ultralytics/blob/v8.4.208/ · `DOCS/` = https://docs.ultralytics.com/ · `REL/` = https://github.com/ultralytics/ultralytics/releases/tag/

## Version and weights
- Pin `ultralytics==8.4.208` (PyPI, uploaded 08.11.2026; https://pypi.org/pypi/ultralytics/json). Releases come almost daily and change defaults, so pin the version **and** pass `conf`, `iou`, `max_det`, `nms` explicitly in every call.
- Weights `yolo26n-seg.pt` (6.7 MB), `yolo26s-seg.pt` (23.5 MB), `yolo26m-seg.pt` (54.8 MB) exist since 8.4.0 (`DOCS/models/yolo26/`, `REL/v8.4.0`).
- Kaggle does not list `ultralytics` in its image (https://github.com/Kaggle/docker-python/blob/main/kaggle_requirements.txt): `pip install` with internet on, or attach wheels and weights as a dataset (offline run untested).
- Licence: code and weights AGPL-3.0 (`DOCS/models/yolo26/`, https://www.ultralytics.com/license); coursework is the intended use, anything distributed must be AGPL-3.0. Name it in the Discussion.

## Three findings that change the plan
1. **YOLO26 uses NMS by default again.** Since 8.4.142 predict and val default to the one-to-many head plus NMS (`nms=None`); the NMS-free head needs `nms=False` (`REL/v8.4.142`, `SRC/ultralytics/engine/predictor.py`). Checkpoint selection during training follows the chosen head, so fix it before training.
2. **NMS IoU default for predict/track dropped from 0.7 to 0.5 in 8.4.208.** With touching bees a lower value suppresses real neighbours: always pass `iou` explicitly.
3. **Tiny datasets and gradient accumulation.** `nbs=64` with `batch=4` means one optimizer step per 16 batches (`SRC/ultralytics/engine/trainer.py`); with 10 images that is about one step per 5 epochs. Set `nbs` equal to `batch`.

## Small objects and strips
- Mask prototypes are still input/4 (`Proto26`, `SRC/ultralytics/nn/modules/block.py`): a 40 px bee is about 10 cells long. `mask_ratio` only sets the resolution of the training loss (4 = default, 2 = half resolution), not of the predicted masks. **Memory (found 10.11. on Kaggle, decision 55):** with mask_ratio 2, `v8SegmentationLoss` upsamples the prototypes to the 544 × 544 training masks and computes the loss for every candidate prediction (~10 per bee), so memory grows with the bees in a mosaic image; it ran out of memory on the T4 at batch 2. Hence mask_ratio 4.
- `imgsz=1088`: the 1080 px side is resized to 1088 (factor 1.007) in train, val and predict. `imgsz` is a single number for training.
- `rect=False` (default): mosaic tiles four strips into 1088 × 1088. `rect=True`: batches of 416/448 × 1088, but mosaic, mixup and cutmix are switched off (`SRC/ultralytics/data/dataset.py`).
- `overlap_mask=True` (default) makes training masks mutually exclusive; `retina_masks=True` matters for predict only.
- Full-resolution masks for our scorer: `predict(..., retina_masks=True)`, then `r.masks.data` (N × 400 × 1080, aligned with `r.boxes.conf` and `r.boxes.cls`; `r.masks` is `None` without detections). Don't go through `masks.xy` (holes and fragments are lost).
- Ultralytics' own val mAP knows no ignore regions and compares masks at reduced resolution; `best.pt` is chosen on it. Reported numbers come from `scripts/22_eval_masks.py` only (decision 41).

## Kaggle and Mac
- `data.yaml` without `path` resolves relative to the yaml's folder (`check_det_dataset`, `SRC/ultralytics/data/utils.py`); pass the absolute yaml path.
- On a read-only dataset folder the label cache is not saved (only a log line). **On the Mac the same code writes `train.cache`/`val.cache` into `data/converted/<name>/yolo/labels/`**: new files inside `data/`, see open questions.
- Mac debug run on `device="cpu"`: MPS has a history of silently wrong boxes on wide images (issues #25782, #23140, #24399, all closed); the final scoring is on CPU anyway (decision 34).

## Trackers (Phase 4)
Six built-in configs: `botsort`, `bytetrack`, `ocsort`, `deepocsort`, `fasttrack`, `tracktrack`; default is `tracktrack.yaml` since 8.4.76 (`DOCS/modes/track/`, `REL/v8.4.76`). Tracking works with segmentation models and keeps the masks; needs `lap>=0.5.12`. Always name the tracker explicitly.

## Draft arguments (starting point, not sourced for 10–40 images)
```python
model = YOLO("yolo26s-seg.pt")
model.train(data="/kaggle/input/<ds>/data.yaml", imgsz=1088, epochs=100, patience=30, batch=4, nbs=4,
            optimizer="AdamW", lr0=0.001, seed=0, deterministic=True, mask_ratio=4, overlap_mask=True,  # 2 = out of memory, decision 55
            rect=False, mosaic=0.5, close_mosaic=10, mixup=0.0, cutmix=0.0, copy_paste=0.0, nms=None)
model.predict(source=img_dir, imgsz=1088, retina_masks=True, conf=0.001, iou=0.7, max_det=300, nms=None,
              device="cpu", stream=True)
```
`optimizer`, `lr0`, `mosaic=0.5` follow Ultralytics' small-dataset recipe (`DOCS/guides/yolo26-training-recipe/`); epochs, patience, batch and `nbs` are our own starting values.

*Note 29.11., after the trainings:* `close_mosaic` counts from the planned last epoch (300 → from epoch 291). Every fine-tuning run stopped early before that (122–273 epochs, `reports/detector/runs.csv`), so mosaic was never switched off.

## Not verified
Kaggle's own docs (GPU quota, internet toggle); whether the Kaggle image already ships `ultralytics`; a fully offline Kaggle run; GPU memory and run time at `imgsz=1088`; MPS behaviour on torch 2.14; whether YOLO26's small-object changes help for 40 px bees (Ultralytics' own COCO claims only).
