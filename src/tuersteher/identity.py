"""Learned bee identity: masked, body-axis-aligned crops and a small CNN embedding (scripts/36e_bee_identity.py trains it,
scripts/33_stays.py --relink-embed uses it in the stitching). Shared here so training and use cannot drift apart."""
import numpy as np

STRIP0, H, W = 700, 400, 1080          # rec 2123: strip rows of the cached mask RLE (scripts/31_detect_video.py)


def crop(gray, d):
    """Masked, body-axis-aligned 64 x 32 crop of one cached detection."""
    import cv2
    from pycocotools import mask as M
    m = M.decode({"size": [gray.shape[0], gray.shape[1]], "counts": d[9].encode()}).astype(bool)   # strip of this recording
    ys, xs = np.nonzero(m)
    if len(xs) < 20:
        return None
    pts = np.stack([xs, ys], 1).astype(np.float32); c = pts.mean(0)
    w, v = np.linalg.eigh(np.cov((pts - c).T))
    ang = float(np.degrees(np.arctan2(v[1, 1], v[0, 1])))
    R = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, 1.0); R[:, 2] += [32 - c[0], 16 - c[1]]
    return cv2.warpAffine(np.where(m, gray, 0).astype(np.uint8), R, (64, 32), flags=cv2.INTER_LINEAR)


def frames_gray(video, idx, y0=STRIP0, h=H):
    import cv2
    from tuersteher.data import read_frames
    return {i: cv2.cvtColor(f[y0:y0 + h], cv2.COLOR_BGR2GRAY) for i, f in read_frames(video, idx)}


def make_net():
    import torch.nn as nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1),
                             nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 128), blk(128, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(128, 64))


def embed(net, x):
    import torch
    import torch.nn.functional as F
    e = net(x) + net(torch.flip(x, [2, 3]))                    # mean over the 180 degree ambiguity of the body axis
    return F.normalize(e, dim=1)


def to_t(c, dev):
    import torch
    return torch.tensor(c[:, None].astype(np.float32) / 255.0, device=dev)


def load(run_dir):
    """The trained embedding network (CPU, eval mode)."""
    import torch
    net = make_net()
    net.load_state_dict(torch.load(run_dir / "weights.pt", map_location="cpu"))
    return net.eval()


def embed_crops(net, crops):
    """Unit-length 64-d embeddings of a list/array of 64 x 32 uint8 crops."""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), 512):
            out.append(embed(net, to_t(np.asarray(crops[i:i + 512]), "cpu")).numpy())
    return np.concatenate(out) if out else np.zeros((0, 64), np.float32)
