# KeyFigure

The one large number of a slide, with what it measures and its interval below.

**When:** at most once per slide. On the Results slide the share of lingering bees; on the Method slide at most one detector figure.

**You provide:** the value, a sentence on what it measures (`body`) and the line with 95 % interval, n and data basis (`label`). No interval, no KeyFigure (lecture S.40–44).

**Rules**
- Value in `display` (192 px / 96 pt, 600, tabular figures), German decimal comma on slides („0,984“, „38 %“).
- `ink` by default; `violet` for the share of lingering bees, `green` only for numbers of our own model.
- The interval line always names interval, n, recording or split, and „vorläufig“ while the number comes from val.
- Not measured yet: the value is a slot, `<span class="ts-slot">‹x›</span>` (keep it short in `display`, or the line breaks). Slots are grey and dashed on purpose; none may remain at the talk.

**Not:** two KeyFigures competing for attention (the preview shows two only for comparison), up or down arrows, percentage rings.
