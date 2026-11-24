"""Design system "Die Türsteher" for every visual in this repo: charts, overlays, contact sheets, renderer frames.

Use:   from tuersteher import style
       style.use("report")                       # matplotlib charts for reports/ (10 pt base)
       style.use("slide")                        # charts drawn at their slide size: 16 pt minimum, as on the slides
       fig = plt.figure(figsize=style.cm(10.72, 12))   # size in cm = size on the PowerPoint slide
       ax.plot(x, y, color=style.C["violet"])
       style.text(img, "right 12", (16, 40))     # IBM Plex Sans on a BGR image (OpenCV)
       img = style.caption(img, "rec2123_seq064 f0120")
       sheet = style.grid(tiles, cols=4)

Source: config/design_system.json, a copy of the design system's tokens.json (decision 64). Colours have roles,
see docs/design_system.md: sage = passing bees, violet = lingering bees, green = our model, baseline grey = baseline,
good / crit / warn = right / false alarm / missed in error overlays only, paper / ink for ground and text.

Why one module: a value lives in one place, so charts, overlays and slides cannot drift apart, and a design change
is one edit in config/. Scripts never write hex codes, RGB tuples or font names themselves.
"""
from __future__ import annotations

import json
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOKENS = json.loads((ROOT / "config/design_system.json").read_text(encoding="utf-8"))
FONT = "IBM Plex Sans"
SLIDE_CM = (33.867, 19.05)      # PowerPoint 16:9
PANEL_CM = (10.72, 19.05)       # evidence panel on the right of every slide (9:16, the clips' format)
BODY_CM = (19.9, 10.2)          # main area left of the panel, below story bar and title (1128 x 578 px)


def _colours() -> dict[str, str]:
    raw = {t["name"]: (t["value"] if isinstance(t["value"], str) else next(iter(t["value"].values())))
           for t in TOKENS["color"]["tokens"]}
    out = {}
    for name, v in raw.items():
        seen = 0
        while v.startswith("{") and seen < 16:                # alias like "{green}"
            v, seen = raw[v[1:-1]], seen + 1
        out[name] = v.lower()
    return out


C: dict[str, str] = _colours()
"""Token name -> hex, aliases resolved (C["pass"] == C["sage"])."""


def _hex(c: str) -> str:
    return C.get(c, c)


def rgb(c: str) -> tuple[int, int, int]:
    """Token name or hex -> (r, g, b) 0-255."""
    h = _hex(c).lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def bgr(c: str) -> tuple[int, int, int]:
    """Token name or hex -> (b, g, r) for OpenCV."""
    return rgb(c)[::-1]


def cm(w: float, h: float) -> tuple[float, float]:
    """Centimetres -> matplotlib figsize in inches. Draw a chart at the size it gets on the slide, then 16 pt stays 16 pt."""
    return w / 2.54, h / 2.54


def pt(token: str) -> float:
    """A px token of the 1920 x 1080 canvas in pt (2 px = 1 pt), e.g. pt("stroke-tau") -> 2.0."""
    for fam in ("spacing", "radius", "stroke"):
        for t in TOKENS.get(fam, {}).get("tokens", []):
            if t["name"] == token:
                return float(str(t["value"]).rstrip("px") or 0) / 2
    raise KeyError(token)


@lru_cache(maxsize=None)
def font_path(weight: int = 400) -> Path | None:
    """Path of the IBM Plex Sans file for this weight (400 or 600), or None if it is not installed."""
    from matplotlib import font_manager as fm
    try:
        p = fm.findfont(fm.FontProperties(family=FONT, weight=weight), fallback_to_default=False)
        return Path(p)
    except ValueError:
        return None


def _font_ok() -> bool:
    if font_path(400) is None:
        warnings.warn(f"{FONT} is not installed: charts and image text fall back to the default font. "
                      "Install it (docs/setup.md) so visuals match the slides.", stacklevel=3)
        return False
    return True


def use(preset: str = "report") -> None:
    """Set matplotlib to the design system. 'report' = 10 pt base for reports/; 'slide' = slide sizes (16 / 22 / 36 pt)."""
    import matplotlib as mpl
    from cycler import cycler
    base, title, sup = {"report": (10, 11, 12), "slide": (16, 22, 22)}[preset]
    family = [FONT, "DejaVu Sans"] if _font_ok() else ["DejaVu Sans"]
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": family, "font.size": base,
        "axes.titlesize": title, "axes.titleweight": 600, "axes.titlelocation": "left", "figure.titlesize": sup,
        "figure.titleweight": 600, "axes.labelsize": base, "xtick.labelsize": base, "ytick.labelsize": base,
        "legend.fontsize": base, "legend.frameon": False,
        "figure.facecolor": C["paper"], "axes.facecolor": C["paper"], "savefig.facecolor": C["paper"],
        "text.color": C["ink"], "axes.labelcolor": C["ink-2"], "xtick.color": C["ink-2"], "ytick.color": C["ink-2"],
        "axes.edgecolor": C["muted"], "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": C["rule"], "grid.linewidth": pt("stroke-hair") * (0.8 if preset == "report" else 1),
        "axes.axisbelow": True, "lines.solid_capstyle": "butt", "lines.dash_capstyle": "butt",
        "axes.prop_cycle": cycler(color=[C["green"], C["violet"], C["sage"], C["baseline"], C["seq-1"], C["seq-3"]]),
        "savefig.dpi": 200 if preset == "report" else 300, "figure.dpi": 100,
    })


# ---------------- text and layout on images (OpenCV BGR arrays) ----------------

@lru_cache(maxsize=None)
def _pil_font(size: int, weight: int):
    from PIL import ImageFont
    p = font_path(weight)
    return ImageFont.truetype(str(p), size) if p else None


def text_width(s: str, size: int = 24, weight: int = 400) -> int:
    f = _pil_font(size, weight)
    if f is None:
        import cv2
        return cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, size / 30, 2)[0][0]
    return int(f.getlength(s))


def text(img: np.ndarray, s: str, org: tuple[int, int], size: int = 24, color: str = "ink", weight: int = 400,
         plate: str | None = None, pad: int = 6) -> np.ndarray:
    """Write s onto a BGR image in IBM Plex Sans. org = top-left of the text; size in px.
    plate = token for a solid ground behind the text (use "paper" on video frames instead of outlined text)."""
    f = _pil_font(size, weight)
    x, y = org
    if plate:
        w = text_width(s, size, weight)
        img[max(0, y - pad):y + int(size * 1.25) + pad, max(0, x - pad):x + w + pad] = bgr(plate)
    if f is None:                                             # fallback: OpenCV's own font
        import cv2
        cv2.putText(img, s, (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, size / 30, bgr(color), 2 if weight >= 600 else 1, cv2.LINE_AA)
        return img
    from PIL import Image, ImageDraw
    pil = Image.fromarray(np.ascontiguousarray(img[:, :, ::-1]))
    ImageDraw.Draw(pil).text((x, y), s, font=f, fill=rgb(color))
    img[:] = np.asarray(pil)[:, :, ::-1]
    return img


def caption(img: np.ndarray, s: str, size: int = 24, weight: int = 400, color: str = "ink", ground: str = "paper") -> np.ndarray:
    """Return img with a caption strip on top: text on the paper ground, never on the pixels."""
    h = int(size * 1.9)
    strip = np.full((h, img.shape[1], 3), bgr(ground), np.uint8)
    text(strip, s, (int(size * 0.5), int(size * 0.35)), size, color, weight)
    return np.vstack([strip, img])


def legend(width: int, items: list[tuple[str, str]], size: int = 24, swatch: str = "fill") -> np.ndarray:
    """A paper strip with colour swatches and labels; items = [(label, token), ...]. Spacing, never middle dots."""
    import cv2
    h = int(size * 2.1)
    strip = np.full((h, width, 3), bgr("paper"), np.uint8)
    x, sw = int(size * 0.5), int(size * 1.2)
    for lab, col in items:
        y0, y1 = int(h / 2 - size * 0.35), int(h / 2 + size * 0.35)
        if swatch == "line":
            if col in ("paper", "paper-2"):                   # a white line needs a muted edge to show on paper
                cv2.line(strip, (x, h // 2), (x + sw, h // 2), bgr("muted"), 5)
            cv2.line(strip, (x, h // 2), (x + sw, h // 2), bgr(col), 3)
        else:
            cv2.rectangle(strip, (x, y0), (x + sw, y1), bgr(col), -1)
            if col in ("paper", "paper-2"):
                cv2.rectangle(strip, (x, y0), (x + sw, y1), bgr("muted"), 1)
        text(strip, lab, (x + sw + int(size * 0.4), int(h / 2 - size * 0.62)), size)
        x += sw + int(size * 0.4) + text_width(lab, size) + int(size * 1.4)
    return strip


def hex_crop(img: np.ndarray, ground: str | None = "paper") -> np.ndarray:
    """Cut img to a regular pointy-top hexagon (the design system's HexImage): centre crop to width : height = 0.866.
    ground = token filled outside the hexagon; None returns BGRA with a transparent outside (for slides)."""
    import cv2
    h, w = img.shape[:2]
    w = min(w, int(h * 0.866))                                # regular hexagon: keep the 0.866 ratio, crop the longer side
    th = int(round(w / 0.866))
    y0, x0 = (h - th) // 2, (img.shape[1] - w) // 2
    im = img[y0:y0 + th, x0:x0 + w]
    pts = np.array([[w / 2, 0], [w, th / 4], [w, 3 * th / 4], [w / 2, th], [0, 3 * th / 4], [0, th / 4]], np.int32)
    mask = np.zeros((th, w), np.uint8)
    cv2.fillPoly(mask, [pts], 255, cv2.LINE_AA)
    if ground is None:
        return np.dstack([im, mask])
    out = np.full_like(im, bgr(ground))
    a = (mask / 255.0)[..., None]
    return (im * a + out * (1 - a)).astype(np.uint8)


def grid(tiles: list[np.ndarray], cols: int, gutter: int = 8, ground: str = "paper") -> np.ndarray:
    """Tiles in rows of `cols` on the paper ground with even gutters (no dark frames)."""
    import cv2
    th = max(t.shape[0] for t in tiles); tw = max(t.shape[1] for t in tiles)
    pad = lambda t: cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, tw - t.shape[1], cv2.BORDER_CONSTANT, value=bgr(ground))
    tiles = [pad(t) for t in tiles] + [np.full((th, tw, 3), bgr(ground), np.uint8)] * (-len(tiles) % cols)
    rows = []
    for r in range(0, len(tiles), cols):
        row = tiles[r:r + cols]
        parts = []
        for i, t in enumerate(row):
            parts.append(t)
            if i < len(row) - 1:
                parts.append(np.full((th, gutter, 3), bgr(ground), np.uint8))
        rows.append(np.hstack(parts))
    out = []
    for i, r in enumerate(rows):
        out.append(r)
        if i < len(rows) - 1:
            out.append(np.full((gutter, r.shape[1], 3), bgr(ground), np.uint8))
    return np.vstack(out)
