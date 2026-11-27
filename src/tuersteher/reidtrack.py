"""Appearance-gated tracker for decision 103/104, attempt A3: BoT-SORT's association with our own per-detection vectors.

The detection cache has no pixels, so every tracker so far ran without appearance. scripts/36m_det_embeddings.py adds a
vector per detection from the identity network trained on hand-followed train bees (decision 93). This tracker feeds them
into Ultralytics' BOTSORT (same two-round assignment as ByteTrack, Kalman in x, y, w, h) and changes one thing: in
BoT-SORT appearance can only make a match easier (min of IoU and appearance cost), here it can also forbid one:
  mode "gate": a track-detection pair whose cosine distance exceeds `gate` is refused (the swap the failure analysis
               measured: the neighbour takes the identity when two bees separate);
  mode "add":  cost = ByteTrack cost + w * cosine distance (a soft version);
  mode "off":  BoT-SORT without appearance (the control, so the effect of appearance is measured on its own).
`alpha` is the weight of the old appearance in the track's running average (BoT-SORT default 0.9).
Sources: Wojke et al. 2017 (DeepSORT), Aharon et al. 2022 (BoT-SORT), Zhang et al. 2022 (ByteTrack).
"""
from types import SimpleNamespace

import numpy as np

DEFAULTS = dict(tracker_type="reid", track_high_thresh=0.6, track_low_thresh=0.1, new_track_thresh=0.7, track_buffer=60,
                match_thresh=0.7, fuse_score=True, mode="gate", gate=0.5, w=0.5, alpha=0.9,
                embeddings="data/embeddings/emb64_tri_gt_tr123_s0_e12")


def make(cfg):
    from ultralytics.trackers.utils import matching
    from ultralytics.trackers.bot_sort import BOTSORT, BOTrack

    args = SimpleNamespace(**{k: cfg[k] for k in ("track_high_thresh", "track_low_thresh", "new_track_thresh", "track_buffer",
                                                  "match_thresh", "fuse_score")},
                           gmc_method="none", proximity_thresh=0.0, appearance_thresh=0.0, with_reid=True, model="auto")

    class GatedTracker(BOTSORT):
        def init_track(self, results, img=None):
            tracks = super().init_track(results, img)
            for t in tracks:
                t.alpha = cfg["alpha"]
            return tracks

        def get_dists(self, tracks, detections):
            d = matching.iou_distance(tracks, detections)
            if self.args.fuse_score:
                d = matching.fuse_score(d, detections)
            if cfg["mode"] == "off" or not len(tracks) or not len(detections):
                return d
            ok_t = np.array([t.smooth_feat is not None for t in tracks])
            ok_d = np.array([t.curr_feat is not None for t in detections])
            e = np.zeros_like(d)
            if ok_t.any() and ok_d.any():
                T_ = np.stack([t.smooth_feat for t in tracks if t.smooth_feat is not None])
                D_ = np.stack([t.curr_feat for t in detections if t.curr_feat is not None])
                e_sub = np.maximum(0.0, 1.0 - T_ @ D_.T)                      # cosine distance of unit vectors
                e[np.ix_(ok_t, ok_d)] = e_sub
            if cfg["mode"] == "gate":
                d = np.where(e > cfg["gate"], 1.0, d)                          # 1.0 = above every match threshold: refused
            elif cfg["mode"] == "add":
                d = d + cfg["w"] * e
            return d

    BOTrack.alpha = cfg["alpha"]
    return GatedTracker(args)


class EmbeddingCache:
    """Per-detection vectors of one sequence list, in detection-cache order (scripts/36m_det_embeddings.py)."""

    def __init__(self, root, folder, rec, seqs, seq_frames):
        self.parts = []
        for s in seqs:
            z = np.load(root / folder / f"rec{rec}_seq{s:03d}.npz")
            self.parts.append((z["emb"].astype(np.float32), z["off"]))
        self.seq_frames = seq_frames

    def frame(self, g, n):
        emb, off = self.parts[g // self.seq_frames]
        f = g % self.seq_frames
        if f + 1 >= len(off):                       # frames beyond the embedded range (--max-frames): no appearance
            return None
        e = emb[off[f]:off[f + 1]]
        if len(e) != n:
            raise ValueError(f"frame {g}: {len(e)} vectors for {n} detections")
        e = np.nan_to_num(e, nan=0.0)               # no vector (low confidence, tiny mask): zero = no appearance
        return e
