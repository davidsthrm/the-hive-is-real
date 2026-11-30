"""CoTracker3-assisted association (`scripts/32_track.py --tracker cotracker`): the detector finds the bees, the point
tracker CoTracker3 (Karaev et al. 2024, offline model, Meta) predicts where each tracked bee moves.

Per chunk of `window` frames: every live track places one query point at its position in the chunk's first frame;
CoTracker3 carries the points through the chunk (also through occlusion: it tracks points jointly, so a bee hidden
under a neighbour is carried along with its surroundings). Per frame, a track's predicted position is its last matched
detection plus the point's displacement since then, replacing ByteTrack's constant-velocity Kalman guess. Matching is
ByteTrack-style in two rounds (confident detections first, then low-confidence ones, which only extend tracks matched
in the previous frame) by centroid distance under a gate;
unmatched detections with conf >= conf_new start tracks; a track unmatched for more than track_buffer frames ends.
Tracks born inside a chunk have no point until the next chunk and keep their last position.

mode="point" (a colleague's scheme, 25.11.): the CoTracker point OWNS the identity. Within a chunk a track is where its
point is; detections are only looked up (nearest within gate_px, Hungarian) to fill the row, never to move an identity.
At each chunk start the point is re-anchored on the nearest confident detection (Hungarian, snap_px), unmatched
confident detections (conf >= conf_new) farther than new_px from every point start new tracks (so a new bee waits at
most one chunk), and a track without any detection under its point for more than track_buffer frames ends.

The board strip is split into two overlapping tiles (x 0-580, 500-1080) so CoTracker's 384 x 512 input keeps a bee at
almost full resolution. Rows are emitted only for matched detections, like the Ultralytics trackers.
"""
import numpy as np
import torch
from ultralytics.trackers.utils.matching import linear_assignment   # lap.lapjv, as in scripts/33_stays.py

DEFAULTS = dict(tracker_type="cotracker", window=16, conf_high=0.6, conf_low=0.1, conf_new=0.7, gate_px=15.0,
                gate_lost_px=25.0, low_active_only=True, track_buffer=60, mode="match", snap_px=10.0, new_px=15.0, tiles=[[0, 580], [500, 1080]], device="mps",
                checkpoint="data/archive/models/cotracker3/scaled_offline.pth")


class CoTrackAssoc:
    def __init__(self, cfg, root):
        from cotracker.predictor import CoTrackerPredictor
        self.c = cfg
        dev = cfg["device"] if (cfg["device"] != "mps" or torch.backends.mps.is_available()) else "cpu"
        self.dev = dev
        self.model = CoTrackerPredictor(checkpoint=str(root / cfg["checkpoint"]), offline=True, window_len=60).to(dev)
        self.tracks = {}            # tid -> dict(anchor=(x, y), aj=index in chunk, lost=frames unmatched)
        self.next_id = 1
        self.buf = []               # [(g, rgb strip, dets)] of the current chunk; buf[0] is already associated (except the first)
        self.first = True

    # -------------------------------------------------------------- per frame
    def push(self, g, img, dets):
        """Add one frame (RGB board strip, cached detections); returns rows (g, tid, det index) once a chunk is complete."""
        self.buf.append((g, img, dets))
        if len(self.buf) == self.c["window"] + 1:
            return self._chunk()
        return []

    def flush(self):
        return self._chunk() if len(self.buf) > (0 if self.first else 1) else []

    # -------------------------------------------------------------- per chunk
    def _points(self, y0):
        """CoTracker positions of every live track over the chunk: tid -> array (len(buf), 2) in strip pixels."""
        out = {}
        if not self.tracks:
            return out
        video = torch.from_numpy(np.stack([b[1] for b in self.buf])).permute(0, 3, 1, 2)[None].float().to(self.dev)
        tiles = self.c["tiles"]
        mid = [(t0 + t1) / 2 for t0, t1 in tiles]
        by_tile = {k: [] for k in range(len(tiles))}
        for tid, t in self.tracks.items():
            x, y = t["anchor"]
            by_tile[int(np.argmin([abs(x - m) for m in mid]))].append(tid)
        for k, tids in by_tile.items():
            if not tids:
                continue
            x0, x1 = tiles[k]
            q = torch.tensor([[0.0, min(max(self.tracks[t]["anchor"][0] - x0, 0), x1 - x0 - 1),
                               min(max(self.tracks[t]["anchor"][1] - y0, 0), video.shape[-2] - 1)] for t in tids],
                             dtype=torch.float32)[None].to(self.dev)
            with torch.no_grad():
                tr, _ = self.model(video[..., x0:x1].contiguous(), queries=q)
            tr = tr[0].cpu().numpy()                                     # (T, N, 2) in tile pixels
            for n, tid in enumerate(tids):
                out[tid] = tr[:, n] + [x0, y0]
        return out

    def _chunk(self):
        if self.c["mode"] == "point":
            return self._chunk_point()
        c, rows = self.c, []
        y0 = self.c["y0"]
        for t in self.tracks.values():
            t["aj"] = 0
        pts = self._points(y0)
        start = 0 if self.first else 1
        for j in range(start, len(self.buf)):
            g, _, dets = self.buf[j]
            tids = list(self.tracks)
            P = np.array([self._pred(t, self.tracks[t], pts, j) for t in tids]).reshape(-1, 2)
            D = np.array([[d[6], d[7], d[4]] for d in dets], np.float64).reshape(-1, 3)
            free_t, free_d = set(range(len(tids))), set(range(len(D)))
            for lo, hi in ((c["conf_high"], 2.0), (c["conf_low"], c["conf_high"])):
                ti = sorted(free_t)
                if lo < c["conf_high"] and c["low_active_only"]:          # as ByteTrack: low-confidence detections only
                    ti = [i for i in ti if self.tracks[tids[i]]["lost"] == 0]   # extend tracks matched in the last frame
                di = [k for k in sorted(free_d) if lo <= D[k, 2] < hi]
                if not ti or not di:
                    continue
                dist = np.hypot(P[ti][:, None, 0] - D[di][None, :, 0], P[ti][:, None, 1] - D[di][None, :, 1])
                gate = np.array([c["gate_lost_px"] if self.tracks[tids[i]]["lost"] else c["gate_px"] for i in ti])[:, None]
                cost = np.where(dist <= gate, dist, 1e6)
                matches, _, _ = linear_assignment(cost, thresh=1e5)
                for a_, b_ in matches:
                    i, d = ti[a_], di[b_]
                    t = self.tracks[tids[i]]
                    t["anchor"], t["aj"], t["lost"] = (D[d, 0], D[d, 1]), j, 0
                    rows.append((g, tids[i], d))
                    free_t.discard(i); free_d.discard(d)
            for i in free_t:
                t = self.tracks[tids[i]]
                t["lost"] += 1
            for d in sorted(free_d):
                if D[d, 2] >= c["conf_new"]:
                    tid = self.next_id; self.next_id += 1
                    self.tracks[tid] = dict(anchor=(D[d, 0], D[d, 1]), aj=j, lost=0, born=j)
                    rows.append((g, tid, d))
            for tid in [t for t, v in self.tracks.items() if v["lost"] > c["track_buffer"]]:
                del self.tracks[tid]
        # the chunk's last frame starts the next chunk: carry every track's position there
        L = len(self.buf) - 1
        for tid, t in self.tracks.items():
            t["anchor"] = tuple(self._pred(tid, t, pts, L))
            t.pop("born", None)
        self.buf = self.buf[-1:]
        self.first = False
        return rows

    @staticmethod
    def _pred(tid, t, pts, j):
        """Last matched position + the CoTracker point's displacement since then (tracks born in this chunk: static)."""
        p = pts.get(tid)
        if p is None or "born" in t:
            return np.array(t["anchor"])
        return np.array(t["anchor"]) + (p[j] - p[t["aj"]])

    # -------------------------------------------------------------- mode "point": the point owns the identity
    @staticmethod
    def _assign(P, D, gate):
        """Hungarian match of points P (n, 2) to detections D (m, >=2) under a distance gate: list of (i, k)."""
        if not len(P) or not len(D):
            return []
        dist = np.hypot(P[:, None, 0] - D[None, :, 0], P[:, None, 1] - D[None, :, 1])
        matches, _, _ = linear_assignment(np.where(dist <= gate, dist, 1e6), thresh=1e5)
        return [(int(i), int(k)) for i, k in matches]

    def _chunk_point(self):
        c, rows = self.c, []
        g0, _, dets0 = self.buf[0]
        D0 = np.array([[d[6], d[7], d[4]] for d in dets0], np.float64).reshape(-1, 3)
        conf0 = np.where(D0[:, 2] >= c["conf_high"])[0]
        tids = list(self.tracks)
        P0 = np.array([self.tracks[t]["anchor"] for t in tids], np.float64).reshape(-1, 2)
        used = set()
        for i, k in self._assign(P0, D0[conf0], c["snap_px"]):          # re-anchor on the nearest confident detection
            self.tracks[tids[i]]["anchor"] = (D0[conf0[k], 0], D0[conf0[k], 1]); used.add(int(conf0[k]))
        for k in conf0:                                                    # new bees: confident, far from every point
            if k in used or D0[k, 2] < c["conf_new"]:
                continue
            if len(P0) and np.hypot(*(P0 - D0[k, :2]).T).min() <= c["new_px"]:
                continue
            tid = self.next_id; self.next_id += 1
            self.tracks[tid] = dict(anchor=(D0[k, 0], D0[k, 1]), lost=0)
        pts = self._points(c["y0"])
        start = 0 if self.first else 1
        tids = list(self.tracks)
        for j in range(start, len(self.buf)):
            g, _, dets = self.buf[j]
            D = np.array([[d[6], d[7], d[4]] for d in dets], np.float64).reshape(-1, 3)
            ok = np.where(D[:, 2] >= c["conf_low"])[0]
            P = np.array([pts[t][j] for t in tids], np.float64).reshape(-1, 2)
            hit = set()
            for i, k in self._assign(P, D[ok], c["gate_px"]):
                rows.append((g, tids[i], int(ok[k]))); hit.add(i)
            for i, t in enumerate(tids):
                self.tracks[t]["lost"] = 0 if i in hit else self.tracks[t]["lost"] + 1
        L = len(self.buf) - 1
        for t in tids:
            self.tracks[t]["anchor"] = tuple(pts[t][L])
        for t in [t for t, v in self.tracks.items() if v["lost"] > c["track_buffer"]]:
            del self.tracks[t]
        self.buf = self.buf[-1:]
        self.first = False
        return rows
