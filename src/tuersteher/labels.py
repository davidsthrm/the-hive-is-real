"""Label helpers: X-AnyLabeling JSON -> clean instance masks -> COCO RLE / YOLO polygons.

Implements annotation policy v1.2 (docs/method/annotation_policy_v1.2.md; rules unchanged since v1.1):
- rule 5: shapes with the same group_id are one bee with several parts (union of their masks)
- rule 6: a pixel claimed by several bees goes to the bee whose centre is closest
- decision 40: light morphological opening of every bee mask (ellipse, 5x5 by default)
Masks are boolean arrays at full labelling-image resolution; they are the single source of truth
for both export formats.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("bee", "bee_crowd")


@dataclass
class Instance:
    label: str                      # "bee" or "bee_crowd"
    mask: np.ndarray                # bool, H x W
    flags: dict = field(default_factory=dict)
    shape_ids: list = field(default_factory=list)   # indices of the source shapes in the JSON
    opened_changed: float = 0.0     # share of pixels changed by the opening
    note: str = ""                  # e.g. "opening removed the mask, kept unopened"


def polygon_mask(points, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(points, float)).astype(np.int32)], 1)
    return m.astype(bool)


def load_instances(json_path: Path) -> tuple[dict, list[Instance]]:
    """Read one X-AnyLabeling file. Shapes with the same (label, group_id) become one instance."""
    d = json.loads(Path(json_path).read_text())
    h, w = d["imageHeight"], d["imageWidth"]
    groups: dict = {}
    for i, s in enumerate(d["shapes"]):
        if s["label"] not in CLASSES:
            raise ValueError(f"{json_path.name}: unknown label {s['label']!r} (shape {i})")
        if s.get("shape_type", "polygon") != "polygon":
            raise ValueError(f"{json_path.name}: shape {i} is {s.get('shape_type')}, only polygons are supported")
        key = (s["label"], s["group_id"]) if s.get("group_id") is not None else ("_single", i)
        groups.setdefault(key, []).append((i, s))
    out = []
    for parts in groups.values():
        m = np.zeros((h, w), bool)
        flags = {}
        for i, s in parts:
            m |= polygon_mask(s["points"], h, w)
            flags.update({k: bool(v) for k, v in (s.get("flags") or {}).items() if v})
        out.append(Instance(parts[0][1]["label"], m, flags, [i for i, _ in parts]))
    return d, out


def centroid(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    return float(xs.mean()), float(ys.mean())


def overlap_pairs(bees: list[Instance]) -> list[tuple[int, int, int, float]]:
    """All overlapping bee pairs: (i, j, shared pixels, shared / smaller mask)."""
    boxes = [cv2.boundingRect(b.mask.astype(np.uint8)) for b in bees]
    out = []
    for i in range(len(bees)):
        xi, yi, wi, hi = boxes[i]
        for j in range(i + 1, len(bees)):
            xj, yj, wj, hj = boxes[j]
            if xi >= xj + wj or xj >= xi + wi or yi >= yj + hj or yj >= yi + hi:
                continue
            inter = int((bees[i].mask & bees[j].mask).sum())
            if inter:
                out.append((i, j, inter, inter / min(bees[i].mask.sum(), bees[j].mask.sum())))
    return out


def resolve_overlaps(bees: list[Instance]) -> int:
    """Policy rule 6, in place: each shared pixel goes to the bee with the closest centre (of its
    original mask). Returns the number of reassigned pixels."""
    if not bees:
        return 0
    count = np.sum([b.mask for b in bees], axis=0)
    ys, xs = np.nonzero(count > 1)
    if len(ys) == 0:
        return 0
    best_d = np.full(len(ys), np.inf)
    owner = np.full(len(ys), -1)
    for k, b in enumerate(bees):
        cx, cy = centroid(b.mask)
        sel = b.mask[ys, xs]
        d = np.hypot(xs - cx, ys - cy)
        upd = sel & (d < best_d)
        best_d[upd], owner[upd] = d[upd], k
    for k, b in enumerate(bees):
        lose = b.mask[ys, xs] & (owner != k)
        b.mask[ys[lose], xs[lose]] = False
    return len(ys)


def open_masks(bees: list[Instance], kernel: int) -> None:
    """Decision 39, in place: morphological opening with an elliptical kernel (0 = off).
    If the opening would delete a bee completely, the unopened mask is kept and noted."""
    if kernel <= 0:
        return
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    for b in bees:
        o = cv2.morphologyEx(b.mask.astype(np.uint8), cv2.MORPH_OPEN, ker).astype(bool)
        if not o.any():
            b.note = "opening removed the whole mask; unopened mask kept"
            continue
        b.opened_changed = float((b.mask ^ o).sum() / b.mask.sum())
        b.mask = o


def n_parts(mask: np.ndarray) -> int:
    return cv2.connectedComponents(mask.astype(np.uint8))[0] - 1


def mask_to_polygon(mask: np.ndarray) -> np.ndarray:
    """One closed polygon (N x 2, pixel coordinates) for a YOLO label line.
    Several parts are joined by zero-width bridges between their closest points (same idea as
    ultralytics.data.converter.merge_multi_segment), so the instance stays one line."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    parts = [c.reshape(-1, 2) for c in sorted(cs, key=cv2.contourArea, reverse=True)]
    poly = parts[0]
    for p in parts[1:]:
        d = np.linalg.norm(poly[:, None, :].astype(float) - p[None, :, :].astype(float), axis=2)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        a = np.roll(poly, -i, axis=0)
        b = np.roll(p, -j, axis=0)
        poly = np.vstack([a, a[:1], b, b[:1]])    # ... a_i -> b_j ... b_j -> back to a_i
    return poly


def rle(mask: np.ndarray) -> dict:
    """Compressed COCO RLE (counts as str), as pycocotools expects for segmentation."""
    from pycocotools import mask as M
    r = M.encode(np.asfortranarray(mask.astype(np.uint8)))
    r["counts"] = r["counts"].decode("ascii")
    return r


def bbox(mask: np.ndarray) -> list[float]:
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    return [float(x), float(y), float(w), float(h)]
