# Design rules – figures and slide visuals

Binding for every agent that draws a chart or a slide visual. Collected 25.11.2026; slide style switched to the deck's design system "Die Türsteher" the same day (decision 91). The slide-style values live in one place, `src/tuersteher/style.py`; if a value changes, change it there and here.

## Two styles

| | **Analysis style** (reports, checks) | **Slide style "Die Türsteher"** (`--visuals`, goes onto the slides) |
|---|---|---|
| where | `reports/detector/*/figures/`, `reports/phase*/…/*.png` | `reports/slides/`, `reports/slides/`, `reports/slides/` |
| reference code | `scripts/25_figures.py` (palette lines 58–61) | `src/tuersteher/style.py` (`style.use("slide")`, tokens, `PANEL_CM`); used by `40_survival.py` / `50_share.py` (`--visuals`) and `51_render_v2.py` |
| background | `#fcfcfb` | **transparent** PNG, for the paper slide (`#fcfcfb`) or the panel (`#f3f2ee`) |
| ink / secondary / muted / grid | `#0b0b0b` / `#52514e` / `#8a8984` / `#e6e5e0` | the same: ink `#0b0b0b`, ink-2 `#52514e`, muted `#8a8984`, rule `#e6e5e0` |
| series colours | blue `#2a78d6`, orange `#eb6834`, neutral `#6f6e69`; sequential ramp `#86b6ef` → `#2a78d6` → `#184f95` | sage `#4f9a70` (passing, areas and marks only), violet `#4b2f9e` (lingering, also as text and for the share), green `#2d6e4e` (our model; the word "passiert"), baseline `#6f6e69`; ramp `#619c7b` → `#2d6e4e` → `#183d2c` (10 / 20 / 40 frames); no other colours, no gradients, no transparency steps |
| status (only for state, never a series) | good `#0ca30c`, warning `#fab219`, critical `#d03b3b` | – |
| font | matplotlib default, 10 pt | IBM Plex Sans 400 / 600 (the slides' font; install it on the Mac that draws), 16 pt = the smallest slide text, figures drawn at their final size in cm |
| title | short, left (analysis only) | **none**: the slide carries the title |
| resolution | 200 dpi | 300 dpi; panel figures exactly 10.72 × 19.05 cm (`style.PANEL_CM`, 9:16) |

## Meaning of colours and marks (same in every figure, renderer included)
- **Sage = passing** (stay shorter than τ), **violet = lingering** (longer than τ), always on their side of the τ line and with a word ("passiert" in green, "verweilt" in violet). Renderer v2: sage mask outline while under τ, violet and thicker once over τ; labels in IBM Plex with a paper halo, "≥" for unknown starts.
- τ is the one strong vertical line (2 pt, ink). Kaplan–Meier as a step curve per recording, censored stays as short vertical ticks.
- Hexagon markers (`marker="h"`) stay as the honeycomb motif of the deck.
- Legacy: `scripts/36b_tracker_grid.py` and `39_detector_story.py` still draw the old "bee look" (honey `#f5b700` / blue `#2a78d6`, Avenir). Their visuals are not on the deck (whiteboard / Q&A only); switch them to `style.py` before any of them goes onto a slide.
- Colour follows the entity, never its rank; the same thing keeps its colour across figures (e.g. V1 hand stays orange in the analysis style, never also used for a model component).

## Rules for every chart
- Every number carries its uncertainty: 95 % interval as a line or band, and n in the label or caption (lecture S.40–42).
- Percentiles or Kaplan–Meier curves for durations, not only means.
- One y-axis only (no dual axes); two measures = two panels on a shared x-axis.
- Legend for ≥ 2 series, no legend for one; text in ink colours, never in a series colour.
- Text inside slide-style figures is **German**, like the slides (decimal comma, "12 %" with a space); analysis figures stay English.
- Charts are drawn from saved numbers only (reports JSON/CSV), never from dataset pixels.
- Claude Code: the dataviz skill's checks apply; other agents follow this file.

## Dataset pixels on slides (decision 88)
- Renderer stills or clips (`scripts/51_render_v2.py --still` / clip) may appear in the presentation file only; never in Git, Notion, the knowledge base or a hosted artifact (they stay git-ignored under `reports/`). Cite "Video: Schutera, thehiveisreal (2026)" on the slide.
- Intro collage (slide 1): `scripts/52_slide_collage.py --final-test --pptx <deck> --out <copy>` cuts one raw frame of 2123 and of 2125 to the panel's box (read from the deck) and puts the stacked picture into the panel; nothing drawn on the frames, only two small chips „Aufnahme 2123/2125“ (10 pt, ink-2 on paper, `--no-labels` to drop). Hand-made collage: `--image` (crop each frame level with its board and to the same board height, so both boards look equally large). Run it after the freeze (2125 is test data).
- `--full --no-bar` renders the whole 9:16 frame, so a clip fills the slide panel exactly (1080 × 1920 = 10.72 × 19.05 cm) and, at `--scale 2`, stays sharp when it is enlarged on the slide.
- Stills are drawn at output resolution (`--scale 2`) so lines and text stay sharp.

## Slide template
The slide design (layout, fonts, colours of the deck) is finished and lives in David's presentation file and his design system "Die Türsteher" (claude.ai artifact), not in this repo; `style.py` copies its tokens. Three slides: Intro · Methode · Ergebnisse & Diskussion (decision 2); text and figure choice per slide: [slides_v0.md](../presentation/slides_v0.md). Agents fill in numbers and pick figures; they do not change the deck design. *(David: add the file name/location and any deck rules here if agents should know them.)*
