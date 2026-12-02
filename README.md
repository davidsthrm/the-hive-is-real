# Die Türsteher – how long do bees stay on the landing board?

Most honeybees cross the landing board of their hive in a second or two; some stay. This project measures the stay of every bee in hive-entrance video and estimates **what share of arriving bees lingers**, per recording and per 5-minute window, with an interval. It measures *how long*, not *what* the bees do.

Solo project for *Intelligence Engineering* (DHBW Ravensburg, Prof. Schutera), presented on 01.12.2026.

![Results slide (German)](docs/slides/slide3_results.png)

## How it works

```
video ──▶ find bees ──▶ follow them ──▶ stays on the board ──▶ survival analysis ──▶ share lingering
         YOLO26s-seg    ByteTrack +      start/end rules;       Kaplan–Meier,          S(τ) per recording
         (masks)        stitching        lost = censored        two processes → τ      and 5-min window
```

Only the detector is learned. When a track breaks, the bee was there *at least* that long. Survival analysis counts such censored stays correctly, which is what makes the share right without perfect tracking.

## Results

| | 2123 (val / test) | 2125 (unseen setup, test) |
|---|---|---|
| Finding bees, mask AP50 (test) | 0.983 (baseline without learning 0.69) | 0.974 (baseline 0.30) |
| Following bees, one track ≥ 80 % of a stay | 40 % / 33 % | 37 % |
| Threshold passing vs. lingering | τ = 4.5 s (95 % interval 2.7–6.9) | |
| **Share of arrivals lingering (> τ)** | **77 % [75–79 %], n = 3,591** | 81 % [75–86 %], n = 538 |
| Share error on hand-clicked clips | −9 / −14 points | +3 points |

The limit is bees hidden under other bees: 73 % (2123) and 83 % (2125) of arrivals end censored. There is one unseen setup only, so no claim of general robustness. Every number with its source: [docs/results/README.md](docs/results/README.md).

**A mistake the test found.** In the first test (25.11.) the share was off by −24 and +14 points on the two test clips. An audit on val and train data traced the error to an uncalibrated rule at the entrance slit that counted track breaks as bees going in. The rule was recalibrated on hand clicks, and the test clips were scored again. The numbers above are therefore not a blind test. The first test stays on record in [test_results.md](docs/results/test_results.md).

## Read more

- [The story of the project](docs/story.md): what was tried, what failed, what I learned
- [Slides](docs/slides/die_tuersteher_folien.pdf) (German PDF; video frames replaced, see below)
- [Method and results docs](docs/README.md), [decision log](docs/decisions.md)
- [German explanation](docs/lernsuite/README.md): method step by step, every number, literature

## Repository

```
scripts/          numbered pipeline scripts (map: scripts/README.md)
src/tuersteher/   shared code: scoring, tracking, stays, survival analysis, test gate, style
config/, splits/  board ROI, ground-truth clip registry, frozen split (versioned)
reports/          script outputs by pipeline step (map: reports/README.md)
docs/             method, results, decisions, story, slides
design/           design system for the slides and figures
notebooks/        Kaggle training notebooks
```

Setup: [docs/reference/setup.md](docs/reference/setup.md). Rerunning the pipeline needs your own access to the gated dataset.

## Licence and data

- **Code and docs:** © 2026 the author (GitHub: davidsthrm), all rights reserved. The repository is public so the work can be read; no licence to reuse it is granted.
- **Dataset:** *Schutera, Mark, thehiveisreal (2026)*, CC-BY-NC-4.0, gated on Hugging Face. No frames, videos, labels, tracks or model weights are in this repository or its history; the slides show placeholders where video frames were.
- **Third-party:** Ultralytics YOLO is AGPL-3.0; the trained weights are not published.
