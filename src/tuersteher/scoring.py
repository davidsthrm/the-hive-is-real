"""Level-1 scoring helpers: prediction format, COCO matching with ignore regions, AP, bootstrap.

Used by scripts/22_eval_masks.py (scorer) and by every script that writes predictions (baseline, detector).

Prediction file = JSON list (or {"info": {...}, "predictions": [...]}) of
    {"file_name": "rec2123_seq027_f0300.png", "category_id": 1, "score": 0.93, "segmentation": <COCO RLE>}
with the mask at full labelling-image resolution; category 1 = bee (2 = bee_crowd, not scored at Level 1).
Write scores with full precision: AP depends on the order of the detections, and rounded scores create ties.
A file must cover every frame of the split; a frame without detections is scored as "found nothing".
Prediction files hold masks derived from dataset frames: keep them under data/predictions/ (git-ignored).

Division of work: pycocotools decides which detection matches which label (the standard COCO rules, incl.
ignore regions); the AP is then computed here from those matches, because the bootstrap has to recompute it
thousands of times for resampled frames. `match` checks on every call that both give the same AP.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as M
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .labels import centroid, load_instances, open_masks, resolve_overlaps, rle

ROOT = Path(__file__).resolve().parents[2]
STRIP = {2123: (700, 1100), 2125: (680, 1120)}   # rows of the full frame shown in the labelling image (split v1)
BEE = 1
IOUS = np.linspace(0.5, 0.95, 10)                # COCO IoU thresholds; index 0 = IoU 0.5
REC = np.linspace(0.0, 1.0, 101)                 # COCO recall grid for AP
MAX_DETS = 1000                                  # per frame; COCO's default of 100 is too low for ~40-150 bees


def pred_record(file_name: str, mask: np.ndarray, score: float, category_id: int = BEE) -> dict:
    """One detection in the prediction-file format."""
    return {"file_name": file_name, "category_id": int(category_id), "score": float(score), "segmentation": rle(mask)}


def roi_in_strip(rec: int) -> np.ndarray:
    """Landing-board polygon (config/roi.json, full-frame pixels) in labelling-image coordinates."""
    poly = json.loads((ROOT / "config/roi.json").read_text())["recordings"][str(rec)]["polygon"]
    return (np.asarray(poly, np.float32) - [0, STRIP[rec][0]]).astype(np.float32)


def on_board(segm: dict, poly: np.ndarray) -> bool:
    """Policy rule 2: the centroid of the visible mask lies inside the ROI polygon."""
    cx, cy = centroid(M.decode(segm).astype(bool))
    return cv2.pointPolygonTest(poly, (cx, cy), False) >= 0


def load_predictions(path: Path, images: list[dict]) -> tuple[list[dict], dict, int]:
    """Read a prediction file. Returns (bee detections with image_id, info, detections of other classes dropped)."""
    raw = json.loads(Path(path).read_text())
    info, raw = (raw.get("info", {}), raw["predictions"]) if isinstance(raw, dict) else ({}, raw)
    by_name = {im["file_name"]: im for im in images}
    unknown = sorted({p["file_name"] for p in raw} - set(by_name))
    if unknown:
        raise ValueError(f"{len(unknown)} predicted frames are not in this split, e.g. {unknown[:3]}")
    out = []
    for p in raw:
        im = by_name[p["file_name"]]
        if list(p["segmentation"]["size"]) != [im["height"], im["width"]]:
            raise ValueError(f"{p['file_name']}: mask size {p['segmentation']['size']} != image {[im['height'], im['width']]}")
        if p["category_id"] == BEE and M.area(p["segmentation"]) > 0:
            out.append({"image_id": im["id"], "score": float(p["score"]), "segmentation": p["segmentation"]})
    return out, info, sum(p["category_id"] != BEE for p in raw)


def lies_in_region(mask: np.ndarray, regions: list[np.ndarray]) -> bool:
    """At least half of the mask lies inside one single region: the rule pycocotools uses to ignore a detection."""
    return any((mask & r).sum() >= 0.5 * mask.sum() for r in regions)


def predictions_from_labels(folder: Path, images: list[dict], anns: list[dict], kernel: int):
    """A second hand labelling (X-AnyLabeling JSONs) as 'predictions' for the human ceiling.

    The files go through the same cleaning as the first labelling (overlaps, opening). Sure bees become
    detections with score 1. Where the second labelling says `bee_crowd` or `unsure` it makes no claim about
    single bees, exactly like the first one: first-labelling bees lying mostly (>= 50 %) in one such region
    (without the pixels of the second labelling's sure bees) are turned into ignore regions and counted, so
    the two labellings are treated the same way.
    Returns (detections, frames that have a label file, annotations of those frames, bees moved to ignore).
    """
    preds, frames, out_anns, moved = [], [], [], 0
    for im in images:
        js = Path(folder) / Path(im["file_name"]).with_suffix(".json").name
        if not js.exists():
            continue
        d, inst = load_instances(js)
        if [d["imageHeight"], d["imageWidth"]] != [im["height"], im["width"]]:
            raise ValueError(f"{js.name}: label size differs from the image")
        bees = [i for i in inst if i.label == "bee"]
        resolve_overlaps(bees)
        open_masks(bees, kernel)
        sure = [b for b in bees if not b.flags.get("unsure") and b.mask.any()]
        preds += [{"image_id": im["id"], "score": 1.0, "segmentation": rle(b.mask)} for b in sure]
        taken = np.any([b.mask for b in sure] or [np.zeros((im["height"], im["width"]), bool)], axis=0)
        vague = [m & ~taken for m in [i.mask for i in inst if i.label == "bee_crowd"] + [b.mask for b in bees if b.flags.get("unsure")]]
        for a in anns:
            if a["image_id"] != im["id"]:
                continue
            if not a["iscrowd"] and lies_in_region(M.decode(a["segmentation"]).astype(bool), vague):
                a = dict(a, iscrowd=1); moved += 1
            out_anns.append(a)
        frames.append(im)
    return preds, frames, out_anns, moved


def match(images: list[dict], anns: list[dict], preds: list[dict]) -> list[dict]:
    """Match detections to labels with pycocotools (greedy by score, per IoU threshold, ignore regions).

    Returns one record per frame (ordered by image id), detections in descending score order:
    score [D], tp / fp [T, D] (T = 10 IoU thresholds; ignored detections are neither), ign [D] at IoU 0.5,
    iou [D] with the matched bee at IoU 0.5 (nan otherwise), board [D] centroid in ROI, dt [D] index into `preds`,
    gt_id [D] id of the matched bee at IoU 0.5 (0 = none), npos = scored bees,
    gt_board = scored bees on the board, plus the image's meta data under "image".
    """
    ids = [a["id"] for a in anns]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("annotation ids must be unique and not 0 (pycocotools reads 0 as 'no match' and merges duplicates)")
    known = {im["id"] for im in images}
    if any(p["image_id"] not in known for p in preds):
        raise ValueError("a detection belongs to a frame that is not scored; pycocotools would drop it silently")
    images = sorted(images, key=lambda im: im["id"])     # pycocotools' order, so equal scores are ranked the same way
    cats = [{"id": BEE, "name": "bee"}]
    dts = [{"id": k + 1, "image_id": p["image_id"], "category_id": BEE, "segmentation": p["segmentation"],
            "score": p["score"], "area": float(M.area(p["segmentation"])), "iscrowd": 0} for k, p in enumerate(preds)]
    with contextlib.redirect_stdout(io.StringIO()):      # pycocotools prints progress lines
        g = COCO(); g.dataset = {"images": images, "annotations": [dict(a) for a in anns], "categories": cats}; g.createIndex()
        d = COCO(); d.dataset = {"images": images, "annotations": dts, "categories": cats}; d.createIndex()
        E = COCOeval(g, d, "segm")
        E.params.imgIds = [im["id"] for im in images]; E.params.catIds = [BEE]; E.params.maxDets = [MAX_DETS]
        E.params.areaRng = [[0, 1e10]]; E.params.areaRngLbl = ["all"]
        E.evaluate(); E.accumulate()
    by_img = {e["image_id"]: e for e in E.evalImgs if e is not None}
    dt_by_id = {x["id"]: x for x in dts}
    polys, out = {}, []
    for im in images:
        poly = polys.setdefault(im["rec"], roi_in_strip(im["rec"]))
        if im["height"] != STRIP[im["rec"]][1] - STRIP[im["rec"]][0]:
            raise ValueError(f"{im['file_name']}: height {im['height']} is not the labelling strip, ROI offset unknown")
        gts = [a for a in anns if a["image_id"] == im["id"]]
        e = by_img.get(im["id"])
        n = len(e["dtIds"]) if e else 0
        if sum(p["image_id"] == im["id"] for p in preds) > MAX_DETS:
            raise ValueError(f"{im['file_name']}: more than {MAX_DETS} detections; export with a higher confidence floor")
        f = {"image": im, "npos": sum(not a["iscrowd"] for a in gts),
             "gt_board": sum(not a["iscrowd"] and on_board(a["segmentation"], poly) for a in gts),
             "score": np.zeros(0), "tp": np.zeros((len(IOUS), 0), bool), "fp": np.zeros((len(IOUS), 0), bool),
             "ign": np.zeros(0, bool), "iou": np.zeros(0), "board": np.zeros(0, bool),
             "dt": np.zeros(0, int), "gt_id": np.zeros(0, int)}
        if n:
            matched, ign = np.asarray(e["dtMatches"]) > 0, np.asarray(e["dtIgnore"]).astype(bool)
            col = {a["id"]: j for j, a in enumerate(E._gts[im["id"], BEE])}     # column of each label in E.ious
            ious = E.ious[im["id"], BEE]
            tp = matched & ~ign
            f.update(score=np.asarray(e["dtScores"], float), tp=tp, fp=~matched & ~ign, ign=ign[0],
                     dt=np.asarray(e["dtIds"], int) - 1,                         # index into preds (for overlays)
                     gt_id=np.where(tp[0], np.asarray(e["dtMatches"][0]), 0).astype(int),   # matched label id at IoU 0.5, 0 = none
                     iou=np.array([ious[k, col[int(e["dtMatches"][0][k])]] if tp[0, k] else np.nan for k in range(n)]),
                     board=np.array([on_board(dt_by_id[i]["segmentation"], poly) for i in e["dtIds"]]))
        out.append(f)
    # self-check: our AP from the matches must equal pycocotools' own accumulate()
    ours = scores(pool(out, 0.0))["ap"]
    theirs = E.eval["precision"][:, :, 0, 0, 0].mean(1)
    if sum(f["npos"] for f in out) and not np.allclose(ours, theirs, atol=1e-9):
        raise AssertionError(f"AP differs from pycocotools: {ours} vs {theirs}")
    return out


def average_precision(tp: np.ndarray, fp: np.ndarray, npos: float) -> np.ndarray:
    """COCO AP per IoU threshold: precision made monotone, read at 101 recall points, averaged.
    tp, fp: [T, N] weights of the detections in descending score order (weight = how often their frame was drawn)."""
    T, N = tp.shape
    if npos <= 0:
        return np.full(T, np.nan)
    if N == 0:
        return np.zeros(T)
    tpc, fpc = np.cumsum(tp, 1), np.cumsum(fp, 1)
    rc = tpc / npos
    pr = tpc / (tpc + fpc + np.spacing(1))
    pr = np.maximum.accumulate(pr[:, ::-1], 1)[:, ::-1]
    ap = np.empty(T)
    for t in range(T):
        i = np.searchsorted(rc[t], REC, side="left")
        ap[t] = np.where(i < N, pr[t, np.minimum(i, N - 1)], 0.0).mean()
    return ap


def pool(frames: list[dict], conf: float) -> dict:
    """Stack the detections of some frames in descending score order (stable, as COCO does)."""
    score = np.concatenate([f["score"] for f in frames] or [np.zeros(0)])
    o = np.argsort(-score, kind="mergesort")
    cat = lambda k: np.concatenate([f[k] for f in frames], 1)[:, o].astype(float)
    return {"img": np.concatenate([np.full(len(f["score"]), i) for i, f in enumerate(frames)] or [np.zeros(0)]).astype(int)[o],
            "score": score[o], "keep": score[o] >= conf, "tp": cat("tp"), "fp": cat("fp"),
            "npos": np.array([f["npos"] for f in frames], float),
            "count_err": np.array([int((f["board"] & ~f["ign"] & (f["score"] >= conf)).sum()) - f["gt_board"] for f in frames]),
            "iou": np.concatenate([f["iou"][f["tp"][0] & (f["score"] >= conf)] for f in frames] or [np.zeros(0)])}


def scores(P: dict, w: np.ndarray | None = None) -> dict:
    """All Level-1 numbers of one pooled group; w = how often each frame counts (None = once, the plain estimate)."""
    w = np.ones(len(P["npos"]), int) if w is None else w
    wd, npos = w[P["img"]], float(w @ P["npos"])
    ap = average_precision(P["tp"] * wd, P["fp"] * wd, npos)
    tp, fp = float((P["tp"][0] * wd)[P["keep"]].sum()), float((P["fp"][0] * wd)[P["keep"]].sum())
    err = np.repeat(P["count_err"], w)
    return {"ap": ap, "AP50": ap[0], "AP50:95": ap.mean(),
            "P": tp / (tp + fp) if tp + fp else np.nan, "R": tp / npos if npos else np.nan,
            "F1": 2 * tp / (tp + fp + npos) if tp + fp + npos else np.nan,
            "count_err": float(np.median(err)) if len(err) else np.nan,
            "count_abs_err": float(np.median(np.abs(err))) if len(err) else np.nan}


def best_f1_conf(P: dict) -> float:
    """Confidence threshold with the highest F1 at IoU 0.5 (operating point; choose on validation data only)."""
    if not len(P["score"]):
        return 0.0
    tp, fp = np.cumsum(P["tp"][0]), np.cumsum(P["fp"][0])
    last = np.r_[P["score"][1:] != P["score"][:-1], True]      # a threshold keeps whole groups of equal scores
    f1 = np.where(last, 2 * tp / (tp + fp + P["npos"].sum()), -1)
    return float(P["score"][int(np.argmax(f1))])


def bootstrap_weights(strata, clusters, B: int, rng: np.random.Generator) -> np.ndarray:
    """B resamples as frame multiplicities [B, n]. Inside each stratum (light phase) the units are drawn with
    replacement: single frames (clusters = None) or whole clusters (sequences) with all their frames."""
    strata = np.asarray(strata); n = len(strata)
    units = np.arange(n) if clusters is None else np.unique(np.asarray(clusters), return_inverse=True)[1]
    W = np.zeros((B, n), int)
    for s in np.unique(strata):
        u = np.unique(units[strata == s])
        times = (rng.choice(u, (B, len(u)))[:, :, None] == u).sum(1)      # [B, units] how often each unit was drawn
        for j, unit in enumerate(u):
            W[:, (units == unit) & (strata == s)] = times[:, [j]]
    return W


def ci95(values) -> tuple[float, float]:
    """95 % percentile interval of bootstrap values."""
    v = np.asarray(values, float)
    if np.isnan(v).all():
        return (np.nan, np.nan)
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return float(lo), float(hi)
