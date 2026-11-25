# Threshold

The signature of the system: stays as horizontal bars on a time axis, divided by a single vertical τ line.

**When:** on the Method slide to explain passing vs. lingering, and on the Results slide once τ is estimated. At most once per slide.

**You provide:** the stays (duration in s, censored or not), the value of τ and the axis length. For an explanation 5–7 schematic bars suffice; then the caption says „Schema“.

**Rules**
- One bar = one stay, always starting at 0 s. Its colour follows the total duration: below τ `pass` (sage), above τ `linger` (violet), the whole bar in one colour.
- The τ line is `ink` in `stroke-tau` (4 px / 2 pt), the only strong vertical on the slide. Above it only „τ“ (or „τ = ‹Wert› s“ as a slot until τ is estimated), in `label-strong`.
- Label directly instead of a legend: „passiert“ in `green` left of τ, „verweilt“ in `violet` right of it, below the axis.
- Censored stays (the bee is still there when the clip ends) run to the end of the axis and carry „zensiert: Clip endet“ in `ink-2`. That is why Kaplan–Meier is needed.
- Square bars (`radius-0`), 32 px high, 16 px apart. In Python: `style.stays(ax, durations, tau, censored)`.

**Not:** gradients between green and violet, a second τ, numbers on every bar.
