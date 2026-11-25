"""Slide style "Die Türsteher": the one source of colours, type and sizes for every visual that goes onto the slides.

The tokens are copied from David's design system "Die Türsteher" (claude.ai artifact, tokens.json, 25.11.2026); the
slide deck itself lives in David's PowerPoint file, not in this repo (docs/presentation/design.md). Every slide visual
(scripts/40_survival.py, 50_share.py, 51_render_v2.py, 52_slide_frames.py with --visuals or for slides) reads them here,
so a colour changes in one place.

Use:
    from tuersteher import style
    style.use("slide")                                  # matplotlib: IBM Plex Sans, ink colours, no top/right spines
    fig = plt.figure(figsize=style.figsize(style.PANEL_CM))   # drawn at its final size: 16 pt here = 16 pt on the slide
    ax.plot(..., color=style.LINGER)
    cv2.line(img, p, q, style.bgr(style.PASS), ...)     # OpenCV wants BGR tuples

Meaning of the colours (same in every figure and in the renderer):
    PASS = sage    passing bees (stay shorter than tau), only areas and marks; as text use GREEN
    LINGER = violet  lingering bees (longer than tau), also as text and for the share of lingering bees
    GREEN          our own model, and the word "passiert"
    BASELINE       the non-learning baseline
    SEQ            learning curve 10 / 20 / 40 training frames (light -> dark)
    GOOD/CRIT/WARN only in error overlays, always with a legend and a word
Text on slides is German; the minimum size is 16 pt; no other colours, no gradients, no transparency steps.
"""
from pathlib import Path

# ---------------------------------------------------------------- colour tokens (hex)
PAPER, PAPER_2, INK, INK_2, MUTED, RULE = "#fcfcfb", "#f3f2ee", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
GREEN, GREEN_DEEP, GREEN_TINT = "#2d6e4e", "#1f5a40", "#dcebe1"
SAGE, VIOLET, BASELINE = "#4f9a70", "#4b2f9e", "#6f6e69"
PASS, LINGER = SAGE, VIOLET
SEQ = {10: "#619c7b", 20: GREEN, 40: "#183d2c"}
GOOD, CRIT, WARN = "#0ca30c", "#d03b3b", "#fab219"

# ---------------------------------------------------------------- type and sizes
FONT = "IBM Plex Sans"                     # install it on the machine that draws (same font as the slides)
FONT_FALLBACK = ["Helvetica Neue", "Arial", "DejaVu Sans"]
PT_LABEL, PT_BODY = 16, 22                 # 16 pt is the smallest text on a slide
CM = 1 / 2.54
PANEL_CM = (10.72, 19.05)                  # the full-height panel, exactly 9:16 like the clips (1080 x 1920)
INTRO_PANEL_CM = (16.23, 19.05)            # bounding box of the slide-1 panel with its honeycomb point (5.5 cm deep)
BODY_CM = (19.87, 12.0)                    # the story side of a slide, between the margins
DPI = 300
TAU_PT, HAIR_PT, CI_PT = 2.0, 1.0, 4.0     # tau line (4 px on the 1920 slide), grid/axes, interval bars


def figsize(size_cm):
    """(width, height) in inches for a size given in cm, e.g. figsize(PANEL_CM)."""
    return size_cm[0] * CM, size_cm[1] * CM


def bgr(hex_colour):
    """'#4b2f9e' -> (158, 47, 75), the order OpenCV draws in."""
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def font_path(weight=400):
    """Path of an installed IBM Plex Sans file (400 or 600) for Pillow text in the renderer, or None if it is missing."""
    from matplotlib import font_manager as fm
    try:
        p = fm.findfont(fm.FontProperties(family=FONT, weight=weight), fallback_to_default=False)
    except ValueError:
        return None
    return p if Path(p).exists() and "plex" in Path(p).name.lower() else None


def use(kind="slide"):
    """Set matplotlib for a slide visual: IBM Plex Sans 16 pt, ink text, muted axes, rule grid, transparent background."""
    import matplotlib as mpl
    if kind != "slide":
        raise ValueError("only the slide style lives here; analysis figures keep scripts/25_figures.py")
    from matplotlib import font_manager as fm
    found = [f for f in [FONT] + FONT_FALLBACK if any(e.name == f for e in fm.fontManager.ttflist)]
    if FONT not in found:
        print(f"Note: {FONT} is not installed; slide visuals fall back to {found[0] if found else 'DejaVu Sans'}. "
              "Install IBM Plex Sans so figures match the slides.")
    mpl.rcParams.update({
        "font.family": found or ["DejaVu Sans"],         # only installed families: no findfont warning per text "font.size": PT_LABEL, "axes.labelsize": PT_LABEL,
        "xtick.labelsize": PT_LABEL, "ytick.labelsize": PT_LABEL, "legend.fontsize": PT_LABEL,
        "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": MUTED, "axes.linewidth": HAIR_PT, "axes.grid": True, "grid.color": RULE,
        "grid.linewidth": HAIR_PT, "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none", "savefig.transparent": True,
        "savefig.dpi": DPI, "figure.dpi": 100, "axes.formatter.use_locale": False,
    })


def de(x, digits=2):
    """German decimal comma: de(0.984, 3) -> '0,984'."""
    return f"{x:.{digits}f}".replace(".", ",")


def pct(x):
    """German percent with a space: pct(0.42) -> '42 %'."""
    return f"{x * 100:.0f} %"
