# Slide

The frame of each of the three slides: the story next to a full-height evidence panel, with the τ edge between them. The panel stands right, left, right (zigzag).

**When:** all three slides (Intro, Method, Results & Discussion; decision 2). Templates: IntroSlide, MethodSlide, ResultsSlide.

**Build (1920 × 1080 px = PowerPoint 16:9, 33.867 × 19.05 cm; 2 px = 1 pt)**
- **Story side** (`.ts-slide__body`): margin 112 px (2.0 cm) to the slide edge, 72 px (1.27 cm) top, bottom and towards the panel. Four rows with 48 px gaps: story bar, title, content, footer.
- **Story bar** (`.ts-story`): a comb row, 3 cells per chapter above the chapter name (fixed 300 px per chapter so Morph keeps it still). Current chapter `ink` and 600, done `muted`, to come `rule`. It alone shows where the talk is; no page numbers.
- **Background combs** (`.ts-combs`): two large hexagons in `paper-2` behind the content, identical on all slides.
- **Title** (`.ts-title`, 72 px / 36 pt): a finding or a question, one line, no full stop.
- **Stations** (`.ts-station`): exactly three per slide, numbered across the talk (1–3, 4–6, 7–9). The number hangs in the margin in `muted`; the heading is a verb or question in 32 px 600, the text 32 px 400. Read left to right, then down.
- **Footer** (`.ts-foot`): hairline, „Die Türsteher“ in `ink` 600, then the data source „Schutera, Mark, thehiveisreal (2026), CC BY-NC 4.0“. Separated by space, never by a middle dot.
- **Panel** (`.ts-panel`): 608 × 1080 px (10.72 × 19.05 cm, x 23.14 cm), exactly 9:16 like the clips. Inner edge = τ line, 4 px `ink` (2 pt). Content: Intro a real frame cut as a comb tip (`.ts-panel--hex`), Method the demo video, Results the Kaplan–Meier curve on `paper-2`.
- **Mirror** (`.ts-slide--mirror`, Method only): panel on the left at x 0, τ edge on its right side, story side on the right with 112 px margins; story bar and numbers move with it.

**You provide:** chapter, title, three stations, panel content.

**Animation:** stations appear one by one (Fade, 0.4 s), the active station is emphasised and the story bar advances per station, Morph between slides; at the end everything is visible at once (README, Animation).

**Not:** content that disappears or replaces other content through animation, agenda or thank-you slide, page numbers, text under 32 px.
