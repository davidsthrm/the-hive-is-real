<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.png"><img alt="how long do bees stay on the landing board? 77 % of arriving bees stay longer than 4.5 s" src="docs/assets/hero-light.png"></picture>

## the-hive-is-real
**how long do bees stay on the landing board?**<br>
all about bees, tracking and survival analysis.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/survival-dark.svg"><img alt="Kaplan–Meier curves of the time arriving bees stay on the board, recordings 2123 and 2125, with τ = 4.5 s marked" src="docs/assets/survival-light.svg"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline-dark.svg"><img alt="Pipeline: video, find bees, follow them, stays, survival, share" src="docs/assets/pipeline-light.svg"></picture>

A segmentation model finds every bee in hive-entrance video. A tracker follows each bee from frame to frame: a new box joins the track whose last box it overlaps most.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/iou-dark.svg"><img alt="Two overlapping boxes around a bee, one from the track and one new. Their overlap divided by the area of both together is 0.62, so the new box joins the track" src="docs/assets/iou-light.svg"></picture>

Each visit to the landing board becomes a stay with a start and an end. When a bee disappears under other bees, the stay is censored: it lasted at least that long. Kaplan–Meier counts those stays correctly, so the share comes out right without perfect tracking. A two-process fit puts the line between passing and lingering at τ = 4.5 s.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/tracks-dark.svg"><img alt="Three bees on the landing board, drawn as one dot per frame. One walks into the hive, one lingers and flies off, one is lost under other bees. On the right each becomes a stay: short, longer than 4.5 s, and censored" src="docs/assets/tracks-light.svg"></picture>

| recording | arrivals staying longer than τ [95 %] | n |
|---|---|---|
| 2123 | **77 %** [75–79 %] | 3,591 |
| 2125 (unseen setup) | 81 % [75–86 %] | 538 |

More in the [story](docs/story.md) and in [every number with its source](docs/results/README.md).

<sub>finished, presented 01.12.2026 at DHBW Ravensburg, dev notes in [docs/dev.md](docs/dev.md)<br>
python, yolo26s-seg, bytetrack, kaplan–meier<br>
data: Schutera, Mark, thehiveisreal (2026), CC-BY-NC-4.0, gated, not in this repo<br>
code and docs © 2026 the author (davidsthrm), all rights reserved, details in [NOTICE.md](NOTICE.md)</sub>
