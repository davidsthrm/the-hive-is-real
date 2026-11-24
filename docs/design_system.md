# Design system – how visuals use it

Every visual this repo makes (charts, error overlays, contact sheets, label checks, the renderer, slide charts) follows the design system "Die Türsteher" (decisions 64, 65). The rules themselves live in the design system (claude.ai artifact, private: https://claude.ai/artifact/4DA9QgS8Q4GfgB8hy9agzo); this page says how the code reaches them.

## One source, one module
- **`config/design_system.json`**: a copy of the design system's `tokens.json` (colours, type sizes, spacing, strokes) with a `meta` block (source, sync date). Named without "token" on purpose: `.gitignore` drops every `*token*` file as a possible secret.
- **`src/tuersteher/style.py`**: the only place that reads it. Scripts never write hex codes, RGB tuples, font names or their own matplotlib styles.
- **`scripts/04_check_style.py`**: finds hard-coded colours, OpenCV fonts and scripts that draw without `style`. Run it before every commit that adds or changes a visual; exit 0 = clean.

## Use
```python
import _bootstrap  # noqa: F401           (scripts only: makes src/ importable)
from tuersteher import style

style.use("report")                      # charts for reports/: paper, ink, IBM Plex Sans, 10 pt base
style.use("slide")                       # charts for the slides: 16 pt minimum, 22 pt titles
fig = plt.figure(figsize=style.cm(10.72, 12))   # draw at slide size (cm): 16 pt stays 16 pt in PowerPoint
ax.plot(x, y, color=style.C["violet"])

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

## Hexagons (decision 66)
The comb is the second motif next to the τ line, in a fixed dose: the story bar as a row of 3 × 3 cells, two large flat-top hexagons in `paper-2` behind every slide (same place on all three), the Intro panel cut as a comb tip (true 120° angle), and up to three bee close-ups per slide as hexagons (`style.hex_crop`). Never hexagons around numbers, icons or text, never as wallpaper. Exact positions and PowerPoint sizes: design system README, section "Waben".

## When the design system changes
Change it in the artifact first, then copy its `project/tokens.json` into `config/design_system.json` (keep the `meta` block, bump `synced`), run `scripts/04_check_style.py`, and re-run the scripts whose pictures should change. The PNGs under `reports/` are git-ignored and rebuilt by their scripts.

## Font
IBM Plex Sans must be installed for matplotlib and for text on images (see [setup.md](setup.md)). Without it, `style` warns and falls back to the default font, so a missing font is visible, never silent.
