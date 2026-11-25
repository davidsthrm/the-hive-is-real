"""The slide design system "Die Türsteher" (Papier) for every chart that goes onto a slide.

Source of the values: David's design system artifact "Die Türsteher" (claude.ai, `project/tokens.json`, read 25.11.2026);
copied here so scripts draw without network. Roles (one colour, one job): sage = passing bees (marks only), violet =
lingering bees (the positive class; also as text), green = our own model / pipeline, baseline = the non-learning
reference, ink / ink-2 / muted for text and axes, rule for the grid. Square corners; points = estimates, square-ended
bars = 95 % intervals; numbers with a decimal comma; slide text German.

Use:  from tuersteher import style; style.use("slide")
      fig = plt.figure(figsize=style.cm(*style.BODY_CM))   # drawn at the size it has on the slide, so 16 pt stays 16 pt
      style.save(fig, path)                                 # PNG at 300 dpi on `paper`
"""
import matplotlib as mpl

C = dict(paper="#fcfcfb", paper2="#f3f2ee", ink="#0b0b0b", ink2="#52514e", muted="#8a8984", rule="#e6e5e0",
         green="#2d6e4e", green_deep="#1f5a40", green_tint="#dcebe1", sage="#4f9a70", violet="#4b2f9e", baseline="#6f6e69",
         seq1="#619c7b", seq2="#2d6e4e", seq3="#183d2c", good="#0ca30c", crit="#d03b3b", warn="#fab219")
C["pass"], C["linger"] = C["sage"], C["violet"]

FONTS = ["IBM Plex Sans", "Helvetica Neue", "Arial", "DejaVu Sans"]
PT = dict(label=16, body=22, title=36)                    # PowerPoint sizes of the design system (label = the minimum)
PANEL_CM = (10.72, 19.05)                                 # the full-height evidence panel (9:16)
BODY_CM = (19.8, 12.0)                                    # the story side next to the panel, below the title
STROKE = dict(hair=1.0, tau=2.0, ci=4.0)                  # pt (2 px = 1 pt on the 1920 slide): grid/axes, τ line, interval bar
DOT = 14                                                   # pt: diameter of an estimate point (28 px)


def cm(w, h):
    return w / 2.54, h / 2.54


def use(kind="slide"):
    """matplotlib defaults for the slide style (fonts, colours, recessive axes)."""
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONTS, "font.size": PT["label"],
        "figure.facecolor": C["paper"], "axes.facecolor": C["paper"], "savefig.facecolor": C["paper"],
        "text.color": C["ink"], "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"], "ytick.color": C["ink2"],
        "axes.edgecolor": C["muted"], "axes.linewidth": STROKE["hair"], "grid.color": C["rule"], "grid.linewidth": STROKE["hair"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "xtick.major.width": STROKE["hair"], "ytick.major.width": STROKE["hair"], "xtick.labelsize": PT["label"],
        "ytick.labelsize": PT["label"], "axes.labelsize": PT["label"], "legend.fontsize": PT["label"], "legend.frameon": False,
        "axes.formatter.use_locale": False, "lines.solid_capstyle": "butt", "savefig.dpi": 300,
    })


def de(x, nd=2, sign=False):
    """German number: decimal comma, optional sign with a real minus."""
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "−").replace(".", ",")


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor=C["paper"])
    print(f"wrote {path}")
