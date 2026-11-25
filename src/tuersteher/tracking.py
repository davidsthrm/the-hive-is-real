"""Own tracker for a fixed camera at 60 fps: mask centroids or mask overlap, merge-aware (Phase 4, tracker search 21.11.).

Why: on the V1 val paths the box trackers (ByteTrack, OC-SORT, BoT-SORT, TrackTrack) switch identity 9-21 times per
hand-clicked stay at detection confidence ~0.7, although the bee is detected in ~90 % of its frames and detection gaps are
short (p99 35 frames). Bees are long and sit diagonally side by side, so their axis-aligned boxes overlap and box IoU
confuses neighbours. At 59.94 fps a walking bee moves ~2 px per frame while its neighbours' centroids are 11-28 px away
(the high-frame-rate "IoU tracker" idea of Bochinski et al. 2017, AVSS, https://doi.org/10.1109/AVSS.2017.8078516, with
mask centroids or mask overlap instead of boxes and a SORT-style lost-track memory).

Per frame (ByteTrack's two-stage idea, Zhang et al. 2022, without its Kalman filter):
1. Alive tracks (last seen <= track_buffer frames ago) predict their position: last centroid (+ velocity x frames if
   vel_alpha > 0; velocity is an exponential average of the per-frame displacement).
2. Stage 1: confirmed tracks vs. detections with conf >= conf_high; Hungarian assignment (lap.lapjv).
   assoc centroid: cost = distance + lost_penalty_px x frames lost, allowed within gate = min(gate_px + gate_grow_px x
   frames lost, gate_max_px).
   assoc mask: cost = 1 - mask IoU between the track's stored mask and the detection's mask (pycocotools on the cached
   RLE) if IoU >= iou_min, else 1 + distance / gate_max_px within the gate; + lost_penalty per lost frame.
3. Stage 2: still unmatched confirmed tracks vs. detections with conf_low <= conf < conf_high.
4. Stage 3: tentative tracks (fewer than min_hits matches) vs. the remaining high detections; a tentative track that
   misses a frame is dropped.
5. Unmatched detections with conf >= conf_new start a tentative track (confirmed at once if min_hits <= 1).
Rows of a tentative track are held back and written once it is confirmed, so confirmed tracks keep their first frames.

merge_aware (assoc mask, 21.11.): the V1 diagnosis showed that 70 % of the tracks that die lose their bee to an OLDER
neighbour track within one frame: two touching bees become one merged mask, the neighbour's track takes it and stores
the merged shape, and after the split it can take our bee. With merge_aware:
- a detection that covers the stored masks of two or more alive tracks (intersection >= share_ioa of each stored mask),
  or whose area is outside [area_lo, area_hi] x the track's reference area, is a guarded match: the track stays alive
  but keeps its stored mask, reference area and position (written rows carry the kept position);
- an alive track whose stored mask lies inside such a merged detection matched to another track shares it (stays alive,
  kept position), so neither bee loses its identity while they touch;
- no new track starts on a detection that covers an alive track's stored mask by >= share_ioa (that bee has a track).
"""
import numpy as np

DEFAULTS = dict(tracker_type="centroid", assoc="centroid", conf_high=0.5, conf_low=0.1, conf_new=0.5, gate_px=12.0,
                gate_grow_px=1.0, gate_max_px=40.0, track_buffer=60, vel_alpha=0.0, lost_penalty_px=0.05, min_hits=1,
                iou_min=0.1, lost_penalty=0.002, merge_aware=False, share_ioa=0.5, area_lo=0.6, area_hi=1.6, area_ema=0.1)
BIG = 1e6


def _iou(a, b):
    from pycocotools import mask as M
    if not a or not b:
        return np.zeros((len(a), len(b)))
    return np.asarray(M.iou(a, b, [0] * len(b)), float).reshape(len(a), len(b))


class CentroidTracker:
    def __init__(self, cfg):
        unknown = set(cfg) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown centroid tracker keys: {sorted(unknown)}")
        self.c = {**DEFAULTS, **cfg}
        if self.c["merge_aware"] and self.c["assoc"] != "mask":
            raise ValueError("merge_aware needs assoc mask")
        self.tracks = []
        self.next_id = 1
        self.rles = None

    def _assign(self, tracks, D, idx, f):
        if not tracks or not idx:
            return [], list(tracks), list(idx)
        from ultralytics.trackers.utils.matching import linear_assignment
        c = self.c
        lost = np.array([f - t["f"] - 1 for t in tracks], float)
        P = np.array([[t["x"] + t["vx"] * (f - t["f"]), t["y"] + t["vy"] * (f - t["f"])] for t in tracks])
        Q = D[idx, :2]
        dist = np.hypot(P[:, None, 0] - Q[None, :, 0], P[:, None, 1] - Q[None, :, 1])
        gate = np.minimum(c["gate_px"] + c["gate_grow_px"] * lost, c["gate_max_px"])
        if c["assoc"] == "mask":
            iou = _iou([t["rle"] for t in tracks], [self.rles[k] for k in idx])
            cost = np.where(iou >= c["iou_min"], 1 - iou, np.where(dist <= gate[:, None], 1 + dist / c["gate_max_px"], BIG))
            cost = np.where(cost < BIG, cost + c["lost_penalty"] * lost[:, None], BIG)
        else:
            cost = dist + c["lost_penalty_px"] * lost[:, None]
            cost[dist > gate[:, None]] = BIG
        m, ua, ub = linear_assignment(cost, thresh=BIG - 1)
        return [(tracks[i], idx[j]) for i, j in m], [tracks[i] for i in ua], [idx[j] for j in ub]

    def _emit(self, t, f, k, x, y, out):
        t["rows"].append((f, k, x, y))
        if t["hits"] >= self.c["min_hits"]:
            out.extend((ff, t["id"], kk, xx, yy) for ff, kk, xx, yy in t["rows"])
            t["rows"] = []

    def _hit(self, t, D, k, f, out, guarded=False):
        """Match track t with detection k in frame f; a guarded match keeps the stored mask, area and position."""
        t["hits"] += 1
        if guarded:
            t["f"] = f
            self._emit(t, f, k, t["x"], t["y"], out)
            return
        x, y = float(D[k, 0]), float(D[k, 1])
        a = self.c["vel_alpha"]
        if a > 0 and t["hits"] > 1:
            dt = max(f - t["f"], 1)
            t["vx"] = a * (x - t["x"]) / dt + (1 - a) * t["vx"]
            t["vy"] = a * (y - t["y"]) / dt + (1 - a) * t["vy"]
        t.update(x=x, y=y, f=f)
        if self.rles is not None:
            t["rle"] = self.rles[k]
            ar = float(D[k, 3])
            t["area"] = ar if t.get("area") is None else (1 - self.c["area_ema"]) * t["area"] + self.c["area_ema"] * ar
        self._emit(t, f, k, x, y, out)

    def update(self, f, D, rles=None):
        """f: frame number; D: N x 4 array (cx, cy, conf, mask area); rles: N COCO RLE dicts (assoc mask).
        Returns [(frame, track_id, det index, x, y)] to write now (x, y = the track's position in that frame)."""
        c, out = self.c, []
        self.rles = rles
        if c["assoc"] == "mask" and rles is None:
            raise ValueError("assoc mask needs the detection masks (rles)")
        self.tracks = [t for t in self.tracks if f - t["f"] <= c["track_buffer"] and (t["hits"] >= c["min_hits"] or t["f"] == f - 1)]
        conf_ = [t for t in self.tracks if t["hits"] >= c["min_hits"]]
        tent = [t for t in self.tracks if t["hits"] < c["min_hits"]]
        hi = [k for k in range(len(D)) if D[k, 2] >= c["conf_high"]]
        lo = [k for k in range(len(D)) if c["conf_low"] <= D[k, 2] < c["conf_high"]]
        m1, rest, hi_left = self._assign(conf_, D, hi, f)
        m2, rest2, _ = self._assign(rest, D, lo, f)
        m3, _, hi_left = self._assign(tent, D, hi_left, f)
        matched = m1 + m2 + m3
        used = {k for _, k in matched}
        ioa = None
        if c["merge_aware"] and conf_ and len(D):
            # share of each alive confirmed track's stored mask that lies inside each detection
            iou = _iou([t["rle"] for t in conf_], list(self.rles))
            At = np.array([t["area"] for t in conf_])[:, None]; Ad = D[:, 3][None, :]
            inter = iou * (At + Ad) / (1 + iou)
            ioa = inter / np.maximum(At, 1)
            pos = {id(t): i for i, t in enumerate(conf_)}
            cover = (ioa >= c["share_ioa"]).sum(0)                 # per detection: how many stored masks it covers
        for t, k in matched:
            guarded = False
            if ioa is not None and id(t) in pos and t.get("area"):
                r = D[k, 3] / t["area"]
                guarded = cover[k] >= 2 or not (c["area_lo"] <= r <= c["area_hi"])
            self._hit(t, D, k, f, out, guarded)
        if ioa is not None:                                        # tracks inside a merged detection share it
            merged = [k for k in used if cover[k] >= 2]
            for t in rest2:
                i = pos.get(id(t))
                if i is None or not merged:
                    continue
                k = max(merged, key=lambda kk: ioa[i, kk])
                if ioa[i, k] >= c["share_ioa"]:
                    self._hit(t, D, k, f, out, guarded=True)
        spawn = hi_left + ([k for k in lo if D[k, 2] >= c["conf_new"] and k not in used] if c["conf_new"] < c["conf_high"] else [])
        for k in spawn:
            if D[k, 2] < c["conf_new"]:
                continue
            if ioa is not None and (ioa[:, k] >= c["share_ioa"]).any():
                continue                                           # an alive track already owns this bee
            t = dict(id=self.next_id, x=float(D[k, 0]), y=float(D[k, 1]), vx=0.0, vy=0.0, f=f, hits=0, rows=[], area=None)
            self.next_id += 1
            self.tracks.append(t)
            self._hit(t, D, k, f, out)
        return out
