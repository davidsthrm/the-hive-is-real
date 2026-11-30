"""Phase 4 step 3e: a learned bee identity (appearance embedding) - train on train sequences, test on V1 val pairs.

Run:  .venv/bin/python scripts/36e_bee_identity.py --build              tracks (P1) + crops + triplets of the train sequences, V1 pairs
      .venv/bin/python scripts/36e_bee_identity.py --train --seed 0     train the embedding (MPS if available)
      .venv/bin/python scripts/36e_bee_identity.py --eval --run <name>  AUC on the V1 pairs; also the untrained baselines
Input:  data/detections/y26s_l12_n40_s0/ (detector v1 cache), data/raw/videos/ (pinned OpenCV decoding),
        data/ground_truth/stays_V1_*.csv (val GT paths, evaluation only), splits/split_v1.json (train sequences)
Output: data/tracks/rec2123_seqNNN-NNN/y26s_l12_n40_s0__bytetrack_b1s__P1/   P1 tracks of the train sequences (32_track.py)
        data/archive/identity/train_triplets.npz, v1_pairs.npz   crops (derived from frames: data/, git-ignored)
        data/archive/models/identity/<run>/weights.pt + run_info.json   the embedding (seed, settings, data hashes)
        reports/archive/tracking/identity/eval_<run>.json + .md          AUC numbers only (Git)

Why (V1 diagnosis 21.-22.11., decision 83): tracks break where bees touch; position alone cannot tell the neighbour, and an
untrained appearance test on V1 separates the same bee 0.5-2 s later from its nearest neighbour only weakly (AUC 0.59-0.75).
Bozek et al. 2021 (Nat Commun 12:1733) recover ~79 % of trajectories over 5 min only with a CNN trained by a triplet loss.
- Training labels come from P1 tracks on TRAIN sequences: the same track 0.5-2 s later = same bee (positive), the nearest
  other detection at that moment = neighbour (negative). Model labels are allowed in train only (lecture S.46); V1 GT is
  only used to measure (never to train or to pick the epoch... the epoch is fixed in advance).
- Crops: grey frame, background masked out with the detection's mask, rotated to the body axis, 64 x 32 px. The axis has a
  180 degree ambiguity, so the embedding is the mean of the crop and its 180 degree rotation (rotation-invariant).
- A small CNN (4 conv blocks, 64-d output, L2-normalised), triplet loss with margin 0.2: cheap enough for the Mac.
"""
import argparse
import csv
import gzip
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--build", action="store_true")
ap.add_argument("--train", action="store_true")
ap.add_argument("--eval", action="store_true")
ap.add_argument("--seqs", type=int, nargs="*", default=[16, 21, 38, 44, 50, 56, 76, 84], help="train sequences (rec 2123)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--from-gt", action="store_true", help="build triplets from David's clicked train windows (decision 84, "
                "config/train_tracks_v1.json) instead of P1 tracks: clean positives and clicked-bee negatives")
ap.add_argument("--data", choices=["tracks", "gt"], default="tracks", help="train on P1-track triplets (default) or clicked ones")
ap.add_argument("--resume", action="store_true", help="continue training from the last epoch checkpoint of this seed")
ap.add_argument("--tag", default="", help="suffix for the clicked-window triplets and the run name (a new data version, e.g. _tr123)")
ap.add_argument("--run", help="model run name for --eval (default: the one --train just wrote)")
a = ap.parse_args()

DET = ROOT / "data/detections/y26s_l12_n40_s0"
ID = ROOT / "data/archive/identity"
from tuersteher.identity import H, STRIP0, W, crop, embed, frames_gray, make_net, to_t  # noqa: E402  (shared with 33_stays.py)
P1 = ["--tracker", "bytetrack", "--buffer-s", "1", "--set", "track_high_thresh=0.6", "new_track_thresh=0.7", "match_thresh=0.7", "--tag", "P1"]
GRID, DTS = 30, (30, 60, 120)


def load_dets(seq):
    out = {}
    with gzip.open(DET / f"rec2123_seq{seq:03d}.jsonl.gz", "rt") as fh:
        for line in fh:
            d = json.loads(line); out[d["f"]] = d["dets"]
    return out


# ---------------------------------------------------------------- build
if a.build and not a.from_gt:
    ID.mkdir(parents=True, exist_ok=True)
    split = json.loads((ROOT / "splits/split_v1.json").read_text())["blocks_rec2123"]
    bad = [s for s in a.seqs if s not in split["train"]]
    if bad:
        sys.exit(f"Stopped: {bad} are not train sequences (split_v1)")
    crops, A, Pp, N = [], [], [], []
    for s in a.seqs:
        tdir = ROOT / f"data/archive/tracks/rec2123_seq{s:03d}-{s:03d}/y26s_l12_n40_s0__bytetrack_b1s__P1"
        if not (tdir / "tracks.csv.gz").exists():
            subprocess.run([sys.executable, "scripts/32_track.py", "--rec", "2123", "--seqs", str(s)] + P1, cwd=ROOT, check=True,
                           capture_output=True)
        tr = {}
        with gzip.open(tdir / "tracks.csv.gz", "rt") as fh:
            for r in csv.DictReader(fh):
                f = int(r["seq_frame"])
                if f % GRID == 0:
                    tr[(f, int(r["track_id"]))] = int(r["det"])
        dets = load_dets(s)
        fr = sorted({f for f, _ in tr})
        gray = frames_gray(ROOT / f"data/raw/videos/rec2123_seq{s:03d}.mp4", fr)
        cid = {}

        def get(f, k):
            if (f, k) not in cid:
                c = crop(gray[f], dets[f][k])
                cid[(f, k)] = None if c is None else len(crops)
                if c is not None:
                    crops.append(c)
            return cid[(f, k)]
        n0 = len(A)
        for (f, t), k in tr.items():
            for dt in DTS:
                k2 = tr.get((f + dt, t))
                if k2 is None:
                    continue
                D = dets[f + dt]; b = D[k2]
                nb = [j for j, d in enumerate(D) if j != k2 and d[4] >= 0.25 and np.hypot(d[6] - b[6], d[7] - b[7]) <= 40]
                if not nb:
                    continue
                j = min(nb, key=lambda j: np.hypot(D[j][6] - b[6], D[j][7] - b[7]))
                ia, ip, ineg = get(f, k), get(f + dt, k2), get(f + dt, j)
                if None not in (ia, ip, ineg):
                    A.append(ia); Pp.append(ip); N.append(ineg)
        print(f"seq {s:03d}: {len(A) - n0} triplets, {len(crops)} crops so far")
    np.savez_compressed(ID / "train_triplets.npz", crops=np.stack(crops), a=np.array(A), p=np.array(Pp), n=np.array(N), seqs=np.array(a.seqs))
    # V1 val pairs from the clicked paths (evaluation only), lag-corrected positions (15 frames)
    gt = []
    for r in csv.DictReader(open(ROOT / "data/ground_truth/stays_V1_rec2123_seq063-065.csv")):
        if r.get("status", "done") == "open" or "wasp" in r["flags"] or int(r["start_frame"]) > 1797:
            continue
        s0, e_all = int(r["start_frame"]), int(r["end_frame"])
        wps = sorted(tuple(int(v) for v in w.split(":")) for w in r["waypoints"].split(";") if w)
        wps = [(w[0] - 15, w[1], w[2]) for w in wps if s0 < w[0] - 15 < e_all]
        P = [(s0, float(r["start_x"]), float(r["start_y"]))] + wps + [(e_all, float(r["end_x"]), float(r["end_y"]))]
        gt.append((s0, min(e_all, 1797), P))
    dets = load_dets(63)
    samp = {}
    for i, (s0, e, P) in enumerate(gt):
        for f in range(s0 + (-s0) % GRID, e + 1, GRID):
            x = np.interp(f, [p[0] for p in P], [p[1] for p in P]); y = np.interp(f, [p[0] for p in P], [p[2] for p in P])
            D = [(j, d) for j, d in enumerate(dets[f]) if d[4] >= 0.25]
            dd = sorted((np.hypot(d[6] - x, d[7] - y), j) for j, d in D)
            if not dd or dd[0][0] > 12:
                continue
            b = dets[f][dd[0][1]]
            nb = sorted((np.hypot(d[6] - b[6], d[7] - b[7]), j) for j, d in D if j != dd[0][1])
            samp[(i, f)] = (dd[0][1], nb[0][1] if nb and nb[0][0] <= 40 else None)
    fr = sorted({f for _, f in samp})
    gray = frames_gray(ROOT / "data/raw/videos/rec2123_seq063.mp4", fr)
    vc, cid, rows = [], {}, []
    def vget(f, k):
        if (f, k) not in cid:
            c = crop(gray[f], dets[f][k]); cid[(f, k)] = None if c is None else len(vc)
            if c is not None:
                vc.append(c)
        return cid[(f, k)]
    for (i, f), (kb, kn) in samp.items():
        for dt in DTS:
            nxt = samp.get((i, f + dt))
            if nxt is None or nxt[1] is None:
                continue
            ia, ip, ineg = vget(f, kb), vget(f + dt, nxt[0]), vget(f + dt, nxt[1])
            if None not in (ia, ip, ineg):
                rows.append((ia, ip, ineg, dt))
    R_ = np.array(rows)
    np.savez_compressed(ID / "v1_pairs.npz", crops=np.stack(vc), a=R_[:, 0], p=R_[:, 1], n=R_[:, 2], dt=R_[:, 3])
    print(f"V1 pairs: {len(rows)} (anchor, same bee later, neighbour later)")


if a.build and a.from_gt:
    ID.mkdir(parents=True, exist_ok=True)
    reg = json.loads((ROOT / "config/train_tracks_v1.json").read_text())
    crops, A, Pp, N, used = [], [], [], [], []
    for c in reg["clips"]:
        s = c["seqs"][0]
        gtf = ROOT / f"data/ground_truth/stays_{c['id']}_rec2123_seq{s:03d}-{s:03d}.csv"
        if not gtf.exists():
            continue
        hi = int(round(c["window_s"][1] * 59.94)) - 1
        bees = {}
        for r in csv.DictReader(open(gtf)):
            if r.get("status", "done") == "open" or "wasp" in r["flags"]:
                continue
            s0, e0 = int(r["start_frame"]), int(r["end_frame"])
            wps = sorted(tuple(int(v) for v in w.split(":")) for w in r["waypoints"].split(";") if w)
            wps = [(w[0] - 15, w[1], w[2]) for w in wps if s0 < w[0] - 15 < e0]
            P = [(s0, float(r["start_x"]), float(r["start_y"]))] + wps + [(e0, float(r["end_x"]), float(r["end_y"]))]
            bees[int(r["stay_id"])] = (s0, min(e0, hi), P)
        dets = load_dets(s)
        grid = range(0, hi + 1, GRID)
        at = {}                                                # (frame, bee) -> detection index of the clicked bee
        for b, (s0, e0, P) in bees.items():
            for f in grid:
                if s0 <= f <= e0:
                    x = np.interp(f, [p[0] for p in P], [p[1] for p in P]); y = np.interp(f, [p[0] for p in P], [p[2] for p in P])
                    dd = [(np.hypot(d[6] - x, d[7] - y), j) for j, d in enumerate(dets[f]) if d[4] >= 0.25]
                    if dd and min(dd)[0] <= 12:
                        at[(f, b)] = min(dd)[1]
        gray = frames_gray(ROOT / f"data/raw/videos/rec2123_seq{s:03d}.mp4", sorted({f for f, _ in at}))
        cid = {}

        def get(f, k):
            if (f, k) not in cid:
                cc = crop(gray[f], dets[f][k]); cid[(f, k)] = None if cc is None else len(crops)
                if cc is not None:
                    crops.append(cc)
            return cid[(f, k)]
        n0 = len(A)
        for (f, b), k in at.items():
            for dt in DTS:
                k2 = at.get((f + dt, b))
                if k2 is None:
                    continue
                pb = dets[f + dt][k2]
                others = [k3 for (ff, b3), k3 in at.items() if ff == f + dt and b3 != b and k3 != k2
                          and np.hypot(dets[ff][k3][6] - pb[6], dets[ff][k3][7] - pb[7]) <= 40]
                if not others:
                    continue
                k3 = min(others, key=lambda j: np.hypot(dets[f + dt][j][6] - pb[6], dets[f + dt][j][7] - pb[7]))
                ia, ip, ineg = get(f, k), get(f + dt, k2), get(f + dt, k3)
                if None not in (ia, ip, ineg):
                    A.append(ia); Pp.append(ip); N.append(ineg)
        used.append(c["id"]); print(f"{c['id']} seq {s:03d}: {len(bees)} clicked bees, {len(A) - n0} clean triplets")
    if not A:
        sys.exit("Stopped: no clicked train windows yet")
    np.savez_compressed(ID / f"gt_triplets{a.tag}.npz", crops=np.stack(crops), a=np.array(A), p=np.array(Pp), n=np.array(N), seqs=np.array(used))

if a.train:
    import torch
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    T = np.load(ID / (f"gt_triplets{a.tag}.npz" if a.data == "gt" else "train_triplets.npz"))
    crops, A_, P_, N_ = T["crops"], T["a"], T["p"], T["n"]
    net = make_net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    loss_f = torch.nn.TripletMarginLoss(margin=0.2)
    n, bs = len(A_), 256
    log = []
    run = f"emb64_tri{'_gt' if a.data == 'gt' else ''}{a.tag}_s{a.seed}_e{a.epochs}"
    od = ROOT / "data/archive/models/identity" / run
    od.mkdir(parents=True, exist_ok=True)
    ck, start = od / "checkpoint.pt", 0
    if a.resume and ck.exists():                              # survives a session end or a restart of the Mac
        st = torch.load(ck, map_location=dev)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start, log = st["epoch"], st["log"]; np.random.set_state(st["np_rng"]); torch.set_rng_state(st["torch_rng"])
        print(f"resumed after epoch {start}", flush=True)
    import time
    for ep in range(start, a.epochs):
        t0 = time.time()
        net.train(); perm = np.random.permutation(n); tot = 0.0
        for i in range(0, n - bs + 1, bs):
            ix = perm[i:i + bs]
            xs = [to_t(crops[idx], dev) for idx in (A_[ix], P_[ix], N_[ix])]
            if np.random.rand() < 0.5:                         # label-preserving: brightness jitter, horizontal flip (S.270)
                g = torch.empty(1, device=dev).uniform_(0.8, 1.2)
                xs = [torch.clamp(x * g, 0, 1) for x in xs]
            xs = [torch.flip(x, [3]) if np.random.rand() < 0.5 else x for x in xs]
            ea, ep_, en = (embed(net, x) for x in xs)
            loss = loss_f(ea, ep_, en)
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(ix)
        sched.step()
        log.append(tot / n); print(f"epoch {ep + 1}/{a.epochs}: triplet loss {log[-1]:.4f} ({time.time() - t0:.0f} s)", flush=True)
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep + 1, "log": log,
                    "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state()}, ck)
    torch.save(net.state_dict(), od / "weights.pt")
    (od / "run_info.json").write_text(json.dumps({"date": datetime.now().isoformat(timespec="seconds"), "seed": a.seed, "epochs": a.epochs,
                                                  "triplets": int(n), "train_seqs": T["seqs"].tolist(), "loss_per_epoch": log, "device": dev,
                                                  "data": a.data, "data_sha256": hashlib.sha256((ID / (f"gt_triplets{a.tag}.npz" if a.data == "gt" else "train_triplets.npz")).read_bytes()).hexdigest()[:16]}, indent=1))
    a.run = a.run or run
    print("wrote", od.relative_to(ROOT))


# ---------------------------------------------------------------- eval
if a.eval:
    import torch
    V = np.load(ID / "v1_pairs.npz")
    vc, va, vp, vn, vdt = V["crops"], V["a"], V["p"], V["n"], V["dt"]

    def auc(pos, neg):
        pos, neg = np.asarray(pos), np.asarray(neg)
        return float((pos[:, None] < neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
    res = {}
    X = vc.reshape(len(vc), -1).astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
    Xr = vc[:, ::-1, ::-1].reshape(len(vc), -1).astype(np.float32); Xr /= np.linalg.norm(Xr, axis=1, keepdims=True) + 1e-6
    pix = lambda i, j: 1 - max(X[i] @ X[j], X[i] @ Xr[j])
    res["raw pixels (untrained)"] = {str(dt): auc([pix(i, j) for i, j in zip(va[vdt == dt], vp[vdt == dt])],
                                                  [pix(i, j) for i, j in zip(va[vdt == dt], vn[vdt == dt])]) for dt in DTS}
    if a.run:
        net = make_net(); net.load_state_dict(torch.load(ROOT / "data/archive/models/identity" / a.run / "weights.pt", map_location="cpu")); net.eval()
        with torch.no_grad():
            E = torch.cat([embed(net, to_t(vc[i:i + 512], "cpu")) for i in range(0, len(vc), 512)]).numpy()
        d = lambda i, j: 1 - E[i] @ E[j]
        res[a.run] = {str(dt): auc([d(i, j) for i, j in zip(va[vdt == dt], vp[vdt == dt])],
                                   [d(i, j) for i, j in zip(va[vdt == dt], vn[vdt == dt])]) for dt in DTS}
    out = ROOT / "reports/archive/tracking/identity"; out.mkdir(parents=True, exist_ok=True)
    nm = a.run or "untrained"
    (out / f"eval_{nm}.json").write_text(json.dumps({"pairs": {str(dt): int((vdt == dt).sum()) for dt in DTS}, "auc": res}, indent=1))
    md = [f"# Bee identity on V1 val pairs ({nm})", "", "AUC: same bee later vs. its nearest neighbour later (0.5 = chance).", "",
          "| features | " + " | ".join(f"gap {dt / 59.94:.1f} s (n {int((vdt == dt).sum())})" for dt in DTS) + " |", "|---|---|---|---|"]
    md += [f"| {k} | " + " | ".join(f"{v[str(dt)]:.2f}" for dt in DTS) + " |" for k, v in res.items()]
    (out / f"eval_{nm}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
