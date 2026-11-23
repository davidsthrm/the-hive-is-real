"""Learned track linking (decision 84): features of a candidate link "piece A ends -> piece B starts" and a logistic
regression over them. Shared by scripts/36f_link_model.py (training on hand-clicked train tracks) and
scripts/33_stays.py --relink-model (use), so both compute exactly the same features.

A piece is a list of rows (frame, cx, cy, on_board, det, conf, area) of one track, sorted by frame.
"""
import json

import numpy as np

NAMES = ["gap_s", "abs_gap_s", "dist", "dist_pred", "speed_a", "speed_b", "cos_dir", "log_area_ratio", "conf_a", "conf_b",
         "slit_dy", "n_alt_end", "n_alt_start"]


def _vel(rows, tail, n=10):
    """Mean velocity (px per frame) over the last (tail) or first n rows."""
    r = rows[-n:] if tail else rows[:n]
    if len(r) < 2 or r[-1][0] == r[0][0]:
        return np.zeros(2)
    return np.array([r[-1][1] - r[0][1], r[-1][2] - r[0][2]]) / (r[-1][0] - r[0][0])


def features(a_rows, b_rows, fps, top_y, n_alt_end=0, n_alt_start=0):
    ea, sb = a_rows[-1], b_rows[0]
    g = sb[0] - ea[0]
    va, vb = _vel(a_rows, True), _vel(b_rows, False)
    pred = np.array([ea[1], ea[2]]) + va * max(min(g, 60), 0)          # extrapolate at most 1 s
    d = float(np.hypot(sb[1] - ea[1], sb[2] - ea[2]))
    dp = float(np.hypot(sb[1] - pred[0], sb[2] - pred[1]))
    sa, sb_ = float(np.hypot(*va)), float(np.hypot(*vb))
    cos = float(va @ vb / (sa * sb_)) if sa > 0.2 and sb_ > 0.2 else 0.0
    ar = float(np.log(max(sb[6], 1) / max(ea[6], 1)))
    return [g / fps, abs(g) / fps, d, dp, sa, sb_, cos, ar, ea[5], sb[5], float(ea[2] - top_y(ea[1])), n_alt_end, n_alt_start]


class LinkModel:
    """Standardised logistic regression; p(link is the same bee)."""

    def __init__(self, mean, std, w, b):
        self.mean, self.std, self.w, self.b = np.asarray(mean), np.asarray(std), np.asarray(w), float(b)

    @classmethod
    def fit(cls, X, y, l2=1e-2, iters=3000, lr=0.1, seed=0):
        X, y = np.asarray(X, float), np.asarray(y, float)
        mean, std = X.mean(0), X.std(0) + 1e-9
        Z = (X - mean) / std
        rng = np.random.default_rng(seed)
        w, b = rng.normal(0, 0.01, Z.shape[1]), 0.0
        pw = (1 - y.mean()) / max(y.mean(), 1e-9)                       # balance the classes
        sw = np.where(y == 1, pw, 1.0); sw = sw / sw.mean()
        for _ in range(iters):
            p = 1 / (1 + np.exp(-(Z @ w + b)))
            gr = sw * (p - y)
            w -= lr * (Z.T @ gr / len(y) + l2 * w); b -= lr * gr.mean()
        return cls(mean, std, w, b)

    def prob(self, X):
        Z = (np.asarray(X, float) - self.mean) / self.std
        return 1 / (1 + np.exp(-(Z @ self.w + self.b)))

    def save(self, path, extra=None):
        path.write_text(json.dumps({"features": NAMES, "mean": self.mean.tolist(), "std": self.std.tolist(), "w": self.w.tolist(),
                                    "b": self.b, **(extra or {})}, indent=1))

    @classmethod
    def load(cls, path):
        d = json.loads(path.read_text())
        if d["features"] != NAMES:
            raise ValueError("link model was trained on other features")
        return cls(d["mean"], d["std"], d["w"], d["b"])
