"""Appearance vector for every cached detection (decision 103, attempt A3: appearance inside the frame-to-frame association).

Run:  .venv/bin/python scripts/36m_det_embeddings.py --rec 2123 --seqs 63 64 65 [--model data/archive/models/identity/emb64_tri_gt_tr123_s0_e12]
Out:  data/embeddings/<model>/rec<REC>_seq<NNN>.npz  (local, git-ignored): per frame the embeddings of its detections in cache
      order (float16, NaN for detections below --min-conf or with a mask too small to crop), plus the frame offsets.

Why: the detection cache holds boxes and masks, no pixels, so every tracker ran without appearance (ReID off). The swaps
that break tracks happen in the frame-to-frame assignment when two bees touch (tracking_failures.md: 27 % of bee-frames);
the classic remedy is appearance in the assignment (DeepSORT, Wojke et al. 2017; BoT-SORT, Aharon et al. 2022). The
embedding is our identity network trained on clean pairs of hand-followed TRAIN bees (decision 93); crops are the same
masked, body-axis-aligned 64 x 32 crops as in training (src/tuersteher/identity.py). Test sequences only with --final-test
(through the test gate).
"""
import argparse
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
STRIPS = {2123: (700, 1100), 2125: (680, 1120)}
DET = ROOT / "data/detections/y26s_l12_n40_s0"



def one(job):
    seq, rec, model, min_conf, max_frames = job
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from tuersteher import identity as I
    out = ROOT / "data/embeddings" / Path(model).name / f"rec{rec}_seq{seq:03d}.npz"
    if out.exists():
        return f"{out.name} exists, kept"
    y0, y1 = STRIPS[rec]
    dets = []
    with gzip.open(DET / f"rec{rec}_seq{seq:03d}.jsonl.gz", "rt") as fh:
        for line in fh:
            d = json.loads(line)
            if max_frames and d["f"] >= max_frames:
                break
            dets.append(d["dets"])
    gray = I.frames_gray(ROOT / f"data/raw/videos/rec{rec}_seq{seq:03d}.mp4", list(range(len(dets))), y0, y1 - y0)
    crops, where = [], []
    for f, ds in enumerate(dets):
        for k, d in enumerate(ds):
            if d[4] < min_conf:
                continue
            c = I.crop(gray[f], d)
            if c is not None:
                crops.append(c); where.append((f, k))
    net = I.load(ROOT / model)
    E = I.embed_crops(net, crops) if crops else np.zeros((0, 64), np.float32)
    off = np.cumsum([0] + [len(ds) for ds in dets]).astype(np.int64)
    emb = np.full((off[-1], E.shape[1] if len(E) else 64), np.nan, np.float16)
    for (f, k), e in zip(where, E):
        emb[off[f] + k] = e
    np.savez_compressed(out, emb=emb, off=off)
    return f"{out.name}: {len(dets)} frames, {len(crops)} of {off[-1]} detections embedded"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rec", type=int, required=True)
    ap.add_argument("--seqs", type=int, nargs="+", required=True)
    ap.add_argument("--model", default="data/archive/models/identity/emb64_tri_gt_tr123_s0_e12", help="identity network folder")
    ap.add_argument("--min-conf", type=float, default=0.1, help="embed detections from this confidence (ByteTrack ignores < 0.1)")
    ap.add_argument("--max-frames", type=int, default=0, help="only the first n frames of each sequence (0 = all)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--final-test", action="store_true", help="allow test sequences (after the freeze, through the test gate)")
    a = ap.parse_args()
    
    split = json.loads((ROOT / "splits/split_v1.json").read_text())
    test = set(split["blocks_rec2123"]["test"]) if a.rec == 2123 else set(range(0, 21))
    if set(a.seqs) & test and not a.final_test:
        sys.exit(f"Stopped: {sorted(set(a.seqs) & test)} are test sequences; use --final-test (test gate)")
    if a.final_test:
        from tuersteher import testgate
        testgate.require("36m_det_embeddings.py", f"appearance vectors rec {a.rec} seq {a.seqs}")
    model = Path(a.model)
    OUT = ROOT / "data/embeddings" / model.name
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, a.rec, a.model, a.min_conf, a.max_frames) for s in a.seqs]
    if a.workers == 1:
        for j in jobs:
            print(one(j), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for msg in ex.map(one, jobs):
                print(msg, flush=True)
