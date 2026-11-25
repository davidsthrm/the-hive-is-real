# Design system "Die Türsteher"

The design of everything this project shows: the three German PowerPoint slides (16:9) and every visual the code makes (charts, error overlays, contact sheets, the renderer). Paper, ink and a door: each slide tells the story next to a full-height panel that holds the evidence, and the edge between them is the τ line. The panel swings like a door: right, left, right. Sage passes, violet lingers. The project is still running: every number is a placeholder until it is measured. Decisions 64–67.

## Source of truth and files
This folder and `config/design_system.json` are the source of truth. Change the design here and nowhere else; the claude.ai artifact of the same name is only a viewer for quick looks.

| Path | What |
|---|---|
| `config/design_system.json` | the tokens: colours, type, spacing, panel, strokes (read by code) |
| `src/tuersteher/style.py` | the only reader of the tokens in Python: colours by role, matplotlib presets, slide-sized figures, τ line, intervals, stay bars, Kaplan–Meier, text on images, hexagon crops |
| `design/tokens.css` | CSS custom properties generated from the tokens (`scripts/05_design_css.py`); never edit by hand |
| `design/bundle.css` | component styles for HTML visuals, uses only the CSS tokens |
| `design/components/<Name>/` | `README.md` (rules) and `preview.html` (open in a browser) per component and slide template |
| `scripts/04_check_style.py` | fails on hard-coded colours or fonts and on a stale `tokens.css` |
| `design/using_in_code.md` | how code uses all this, in short |

Change routine: edit the tokens or the files here, run `scripts/05_design_css.py`, then `scripts/04_check_style.py`, then re-run the scripts whose pictures should change. Record the change in `docs/decisions.md`.

## The one idea
The doormen decide at the threshold who only passes and who stays. That is the τ line, and it builds the slides: the story in stations on one side, the evidence on the other (a frame, the demo video, the Kaplan–Meier curve). Intro and Results carry the panel on the right, Method on the left: a zigzag, and with Morph the door swings across between slides. The same line returns in the schema and in every curve, sage (`pass`) on its left, violet (`linger`) on its right. Cover the title and the line still says what this is about.

## Hexagons
The comb is the second motif next to the τ line, in a fixed dose:
- **Story bar as a comb row:** 3 × 3 cells (26 × 30 px, pointy top), each chapter's three cells above its name; current chapter `ink`, done `muted`, to come `rule`.
- **Two background combs** in `paper-2`, flat top, at exactly the same place on every slide: bottom left, cut by the edge (centre 150 / 930 px, radius 360 px), and at the top (centre 1180 / 40 px, radius 250 px). Text may run over them (`ink` on `paper-2` 17.6:1).
- **Images cut as combs:** the Intro panel opens as a comb tip with the true 120° angle; its top and bottom corners stay at the τ edge, only the tip reaches 312 px into the slide, its edge a 2-pt `ink` line. Bee close-ups sit as HexImage, at most three per slide, grouped as a small comb (`style.hex_crop` for images from the repo).
- **Never:** hexagons around numbers, station numbers, icons or text; comb patterns as wallpaper; more than two background combs; coloured combs.

## Orientation: 9 stations
- The talk has 9 stations, three per slide, numbered across the talk: 1–3 Intro, 4–6 Method, 7–9 Results & Discussion. Each station is a verb or a question („4 Finden“, „5 Verfolgen“, „6 Trennen“, „8 Wie viele verweilen?“). Saying "we are at 5" lets everyone find it at once.
- The story bar at the top of the story side shows the 9 comb cells in three chapters.
- Station numbers hang in the margin (`muted`), so the text edge stays calm. Reading order: left to right, then down.
- In order, the stations answer the five grading points (lecture S.16): motivation and literature (1–2), goal (3), method and demo (4–6), result and how well (7–8), limits and next step (9).

## Density
Slides may be full as long as orientation holds.
- Per slide: one title, three stations, one panel. Nothing else.
- Station text at most three lines; 60 to 110 visible words per slide (without footer).
- Content fills the story side down to one line above the footer; no half of the grid stays empty.
- What is not said in the talk is not on the slide. 15 minutes, three slides: about 5 minutes per slide.

## Animation: calm and honest
Animation is welcome when it supports the story; it never multiplies slides.
- **Walk-through and emphasis:** the active station is emphasised (number from `muted` to `ink`, heading bold, a bar or value in the panel turns `violet`), the story bar advances per station; what is not active may step back to `muted` for a moment but stays readable.
- **Allowed:** the three stations appear one after another in story order (Fade, 0.4 s, on click); the panel may appear with the station it proves. Between slides Morph (0.7 s): the background combs stay, the story bar advances and the panel swings across.
- **Not allowed:** content that disappears again, overlaps or replaces other content (no exit animations, no stacked layers), motion paths, zoom, spin, bounce.
- **Check:** the end state of each slide shows at once everything that ever appeared on it, readable and without overlap. Three slides stay three slides.
- The demo video in the panel starts on click; it shows nothing the slide does not already explain.

## Language (slides in German)
- German, sentence case, no full stop at the end of titles. Titles are findings or questions („Wie lange bleibt eine Biene?“, „Wir messen nur die Zeit“), never „Ergebnisse“ or „Überblick“.
- "Wir" as the voice. Fixed words: *Flugbrett*, *Aufenthalt*, *Verweildauer*, *passieren*, *verweilen*, *τ*. Technical terms stay: AP50, F1, Tracking, Kaplan–Meier, ROI.
- We measure *how long*, never *what* a bee does: no „Verhalten“, „wacht“, „ruht“.
- Numbers with decimal comma and a space before units („0,984“, „38 %“, „59,94 fps“), intervals in square brackets with an en dash („[0,980–0,989]“). Every number with interval, n and data basis (S.40–44). Charts made for reports in English keep the decimal point.
- **No middle dots (·) as separators**, on slides or in any visual. Separate with comma, semicolon, line break or space (`.ts-meta`).
- One sentence instead of three; no marketing words, no emojis, no exclamation marks.

## Placeholders
The project runs until shortly before the talk. Every missing value stands at its final place as a slot: grey (`muted`), dashed underline, in angle quotes („‹x› %“, „τ = ‹Wert› s“, „n = ‹n›“, „‹Befund als Satz›“). In PowerPoint: text colour `muted`, dashed underline. So every number has its place before it exists. Before the talk search for „‹“: zero hits.

## Colour
One theme, *paper*. Every colour has exactly one role.
- **Ground:** `paper` for slides and charts, `paper-2` for the panel and the background combs.
- **Text:** `ink` for titles, numbers, text; `ink-2` for sources, axes, captions; `muted` only for station numbers, inactive chapters, lines and slots (as text from 32 px only).
- **Data:** `sage` = passing bees (fills and marks only), `violet` = lingering bees (also as text and for the key figure "share lingering"), `green` = our model and the word „passiert“, `baseline` = the non-learning baseline.
- **Why sage and violet:** lingering is the class we look for and gets the dark, strong colour. The two differ in lightness (2.8:1) and hue and stay apart in red-green and blue-yellow colour blindness (ΔE ≥ 40 in all simulations after Machado et al. 2009). They also always sit on different sides of τ and carry a word.
- **Learning curve:** `seq-1` → `seq-2` → `seq-3` = 10 → 20 → 40 train frames. **Status** `good`, `crit`, `warn` only in error overlays, with a legend.
- **Images:** the landing-board ROI is a `paper` hairline everywhere; text on images goes on a paper strip, never on the pixels.
- No gradients, no ladders of transparency, no other colour.

## Typography
IBM Plex Sans 400 and 600, Plex Mono only for model and script names. Tabular figures everywhere.

| Style | px on 1920 × 1080 | PowerPoint | For |
|---|---|---|---|
| `display` | 192 / 184, 600 | 96 pt | the one key figure (share lingering) |
| `title` | 72 / 80, 600 | 36 pt | slide title, one line |
| `body` | 44 / 60 | 22 pt | chart title, line under the key figure |
| `label`, `label-strong` | 32 / 44 | 16 pt | stations, text, axes, sources, footer |
| `code` | 32 / 44 mono | 16 pt | model names, at most once per slide |

16 pt is the floor. Hierarchy comes from weight and the two large steps (title, key figure), not from many sizes. Report charts (`style.use("report")`) use a 10 pt base because they are read on screen, not projected.

## Grid
- Story side: margin 112 px (2.0 cm) to the slide edge and to the panel on the mirrored slide, otherwise 72 px (1.27 cm); row gap 48 px. Two stations side by side with 48 px between them.
- Panel: 608 × 1080 px (10.72 × 19.05 cm), exactly 9:16 like the clips. Slides 1 and 3 on the right (x 1312 px = 23.14 cm, left edge 4 px `ink` = τ line), slide 2 on the left (x 0, right edge = τ line).
- Space separates content. The only line besides τ is the hairline above the footer. Corners are square (`radius-0`); only data points are round.

## Showing data
- Dot = estimate, square-ended bar = 95 % interval (bootstrap over frames). Label values directly.
- The baseline always next to the model (S.30), the human ceiling as a dashed `ink` line.
- Subgroups apart: 2123 sunny, 2123 even, 2125. 2125 is a single new recording; never "robust".
- Kaplan–Meier as a step curve per recording, censored stays as short vertical ticks, τ as the 2-pt line.
- In code: `style.use("slide")` and `style.slide_figure("panel" | "body")` draw at slide size, so 16 pt stays 16 pt in PowerPoint; `style.tau`, `style.ci`, `style.stays`, `style.km` draw the standard marks; export PNG at 300 dpi.

## PowerPoint
- Slide size "Widescreen (16:9)", 33.867 × 19.05 cm. Conversion: 2 px = 1 pt; 1 cm = 56.7 px.
- **Theme colours:** Text/background dark 1 `ink` #0B0B0B, light 1 `paper` #FCFCFB, dark 2 `ink-2` #52514E, light 2 `paper-2` #F3F2EE; accent 1 `green` #2D6E4E, accent 2 `violet` #4B2F9E, accent 3 `sage` #4F9A70, accent 4 `baseline` #6F6E69, accent 5 `muted` #8A8984, accent 6 `green-tint` #DCEBE1; hyperlink `green`, followed hyperlink `violet`.
- **Theme fonts:** headings IBM Plex Sans SemiBold, body IBM Plex Sans. Install on the presenting machine and embed when saving (Options, "Embed fonts in the file"); otherwise PowerPoint falls back to Arial.
- **Slide masters:** "Türsteher" (panel right), its mirror "Türsteher links" (Method) and "Türsteher Intro" (comb-tip panel), each with story bar, title, footer and panel placeholder (picture or media placeholder 10.72 × 19.05 cm, 2-pt `ink` line on the inner edge).
- **Combs:** shape "Hexagon". Background combs `paper-2`, no line: 12.70 × 11.00 cm at x −3.70 / y 10.90 cm and 8.82 × 7.64 cm at x 16.40 / y −3.11 cm. Story cells 0.46 × 0.53 cm, rotated 90°. Intro panel: picture "Crop to Shape" (pentagon from a rectangle with the tip on the left, 5.50 cm deep) with a 2-pt `ink` line on the tip edges.
- **Demo:** insert the video in the panel, playback "On Click", not in the background, no loop.
- **Animation:** stations "Fade" 0.4 s on click, transition "Morph" 0.7 s; background combs and story bar at identical positions on every slide so Morph keeps them still.

## Images and licence
- Frames and videos from thehiveisreal (CC BY-NC 4.0, gated) go only into the local .pptx: never into Git, Notion, a shared artifact or an upload. The footer names the source on every slide.
- Real frames instead of illustration; portrait stays portrait, borderless in the panel, no frame, no shadow.

## Iconography
No icons. Meaning comes from words, the τ line and colour. Allowed characters: → on axes, ▸ for "play demo", τ.

## What this system does not do
No animation that replaces content, no middle dots as separators, no labels above titles, no boxes in boxes, no pills, no gradients, no italic accents, no mono as decoration, no agenda or thank-you slide, no page numbers.
