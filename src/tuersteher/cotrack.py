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

The board strip is split into two overlapping tiles (x 0-580, 500-1080) so CoTracker's 384 x 512 input keeps a bee at
almost full resolution. Rows are emitted only for matched detections, like the Ultralytics trackers.
"""
import numpy as np
import torch
from ultralytics.trackers.utils.matching import linear_assignment   # lap.lapjv, as in scripts/33_stays.py

DEFAULTS = dict(tracker_type="cotracker", window=16, conf_high=0.6, conf_low=0.1, conf_new=0.7, gate_px=15.0,
                gate_lost_px=25.0, low_active_only=True, track_buffer=60, tiles=[[0, 580], [500, 1080]], device="mps",
                checkpoint="data/models/cotracker3/scaled_offline.pth")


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
