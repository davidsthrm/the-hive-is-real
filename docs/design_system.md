# Design system – how visuals use it

Every visual this repo makes (charts, error overlays, contact sheets, label checks, the renderer, slide charts) follows the design system "Die Türsteher" (decisions 94–97). The full rules, the HTML components and the slide templates live in [design/](../design/README.md), the tokens in `config/design_system.json`; both are the source of truth. The claude.ai artifact of the same name is only a viewer for quick looks, never the place to edit. This page says how the code reaches the system.

## One source, one module
- **`config/design_system.json`**: the tokens (colours, type sizes, spacing, panel, strokes) with a `meta` block. Named without "token" on purpose: `.gitignore` drops every `*token*` file as a possible secret.
- **`design/`**: the rule book (`README.md`), `bundle.css`, the generated `tokens.css` and one folder per component and slide template (`README.md` + `preview.html`, opens in a browser).
- **`src/tuersteher/style.py`**: the only place that reads it. Scripts never write hex codes, RGB tuples, font names or their own matplotlib styles.
- **`scripts/05_design_css.py`**: writes `design/tokens.css` from the tokens, so HTML visuals use the same values.
- **`scripts/04_check_style.py`**: finds hard-coded colours, OpenCV fonts, scripts that draw without `style` and a stale `design/tokens.css`. Run it before every commit that adds or changes a visual; exit 0 = clean.

## Use
```python
import _bootstrap  # noqa: F401           (scripts only: makes src/ importable)
from tuersteher import style

style.use("report")                      # charts for reports/: paper, ink, IBM Plex Sans, 10 pt base
style.use("slide")                       # charts for the slides: 16 pt minimum, 22 pt titles
fig, ax = style.slide_figure("panel")    # drawn at slide size (panel 10.72 cm or "body" 19.9 cm), decimal comma
ax.plot(x, y, color=style.C["violet"])
style.tau(ax, tau_s)                      # the τ line (2 pt ink, label on top)
style.ci(ax, row, value, lo, hi, "green", filled=True)    # dot + square-ended 95 % interval
style.stays(ax, durations, tau_s, censored)              # stay bars: sage below τ, violet above, censored ticks
style.km(ax, t, surv, "ink", "2123", censor_t=ct)        # Kaplan–Meier step curve with censor ticks
style.comma(ax)                           # German decimal comma on number axes (slides)

img = style.caption(img, "rec2123_seq064 f0120")          # text on a paper strip, never on the pixels
style.text(img, "right 12", (16, 40), plate="paper")       # text inside an image, on a paper plate
sheet = style.grid(tiles, cols=4)                          # paper gutters, no dark frames
strip = style.legend(width, [("passiert", "pass"), ("verweilt", "linger")])
crop = style.hex_crop(bee_crop, ground=None)                # regular hexagon, transparent outside: HexImage on a slide
cv2.polylines(img, [roi], True, style.bgr("paper"), 2)     # ROI = paper hairline everywhere
```
`style.PANEL_CM` (10.72 × 19.05) and `style.BODY_CM` (19.9 × 10.2) are the two chart sizes on a slide.

## Colour roles (from the tokens)
| Role | Token | Where |
|---|---|---|
| Passing bee, stay below τ | `pass` = `sage` | stay bars, renderer masks |
| Lingering bee, stay above τ | `linger` = `violet` | stay bars, renderer masks, share of lingering |
| Our model | `green` | detector charts; second model variant `violet` |
| Learning curve 10 / 20 / 40 frames | `seq-1` / `seq-2` / `seq-3` | |
| Baseline | `baseline` | every chart |
| Human ceiling, τ line | `ink` (dashed for human, solid 2 pt for τ) | |
| Right / false alarm / missed | `good` / `crit` / `warn` | error overlays only, with a legend |
| Ignore regions | `muted` | overlays |
| Landing-board ROI | `paper` (white hairline) | every image |
| Ground, text | `paper`, `ink`, `ink-2` | |

No middle dots (·) as separators in any visual text; spacing, commas or semicolons instead.

## Hexagons (decision 96)
The comb is the second motif next to the τ line, in a fixed dose: the story bar as a row of 3 × 3 cells, two large flat-top hexagons in `paper-2` behind every slide (same place on all three), the Intro panel cut as a comb tip (true 120° angle), and up to three bee close-ups per slide as hexagons (`style.hex_crop`). Never hexagons around numbers, icons or text, never as wallpaper. Exact positions and PowerPoint sizes: [design/README.md](../design/README.md), section "Hexagons".

## When the design system changes
Change it here: tokens in `config/design_system.json` (bump `meta.synced`), rules and components in `design/`. Then run `scripts/05_design_css.py` and `scripts/04_check_style.py`, re-run the scripts whose pictures should change, and record the change in `docs/decisions.md`. The PNGs under `reports/` are git-ignored and rebuilt by their scripts. Mirroring a change to the claude.ai viewer is optional.

## Font
IBM Plex Sans must be installed for matplotlib and for text on images (see [setup.md](reference/setup.md)). Without it, `style` warns and falls back to the default font, so a missing font is visible, never silent.
