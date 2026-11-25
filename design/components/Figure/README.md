# Figure

A chart with a finding as its title, directly labelled values and one line of data basis below.

**When:** for every number compared with others (baseline vs. detector vs. human, 2123 vs. 2125, Kaplan–Meier). One Figure per slide; three slides hold little, so only the strongest.

**You provide:** values with 95 % interval (bootstrap over frames), n, split or recording and the one sentence the chart proves.

**Rules**
- Title = the finding as a sentence in `body` 600, no full stop („Der Detektor findet Bienen fast so gut wie ein Mensch“), never „Ergebnisse“.
- Dot (28 px, `radius-dot`) = estimate, square-ended bar in `stroke-ci` = interval. Model `green`, baseline `baseline`, human as a dashed `ink` hairline.
- Values next to the dots in `label`, the model value in `green` 600. No legend where a direct label works.
- Grid in `rule`, no frame top and right, axes start at an honest value and are named.
- Caption in `label` / `ink-2`: split, n, interval method, „vorläufig“ for val numbers; parts separated by semicolons, never middle dots.
- Shares of lingering per recording apart (2123 sunny / 2123 even / 2125), never averaged.
- In Python: `style.use("slide")`, `style.slide_figure(...)`, `style.ci(...)`, `style.tau(...)`, `style.km(...)`.

**Not:** 3D, pies, double axes, values without interval, differences smaller than the seed spread shown as a gain (S.44).
