# dev notes

Everything the README leaves out: how the repository is laid out, how to set it up, how the pipeline runs, where the results are weak and how the README images are made.

## Repository

```
scripts/          numbered pipeline scripts (map: scripts/README.md)
src/tuersteher/   shared code: scoring, tracking, stays, survival analysis, test gate, style
config/, splits/  board ROI, ground-truth clip registry, frozen split (versioned)
reports/          script outputs by pipeline step (map: reports/README.md)
docs/             method, results, decisions, story, slides, README images (docs/assets/)
design/           design system for the slides and figures
notebooks/        Kaggle training notebooks
```

## Setup

Rerunning the pipeline needs your own access to the gated dataset (*Schutera, Mark, thehiveisreal (2026)*, CC-BY-NC-4.0, Hugging Face). Full steps, including Hugging Face tokens and the Kaggle training sessions: [reference/setup.md](reference/setup.md). In short, with Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
hf auth login
python scripts/00_check_env.py
```

## Pipeline

```
video ──▶ find bees ──▶ follow them ──▶ stays on the board ──▶ survival analysis ──▶ share lingering
         YOLO26s-seg    ByteTrack +      start/end rules;       Kaplan–Meier,          S(τ) per recording
         (masks)        stitching        lost = censored        two processes → τ      and 5-min window
```

ByteTrack joins a new box to the track whose last box it overlaps most (intersection over union, IoU); the detector is scored with the same ratio on masks.

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/iou-dark.svg"><img alt="Two overlapping boxes around a bee, one from the track and one new. Their overlap divided by the area of both together is 0.62, so the new box joins the track" src="assets/iou-light.svg"></picture>

Only the detector is learned. When a track breaks, the bee was there *at least* that long; survival analysis counts such censored stays correctly.

| step | script |
|---|---|
| detect | `31_detect_video.py` |
| track | `32_track.py` |
| stays | `33_stays.py` |
| τ | `40_survival.py` |
| share | `50_share.py` |
| score | `22_eval_masks.py` (masks), `36_eval_stays.py` (stays) |

Every script explains itself with `--help`; the full map with every side track is [scripts/README.md](../scripts/README.md), the outputs are mapped in [reports/README.md](../reports/README.md). The current stay typing (decision 115) is `33_stays.py` plus `--frag-gap-s 1 --frag-dist 40 --hive-px 60 --front-px 40`, and `50_share.py --variant C3 --tau 4.5`.

## Results and background

- [results/README.md](results/README.md): every headline number with interval, n and source; [results/test_results.md](results/test_results.md): the one-time test and the rescoring after it
- [story.md](story.md): what was tried, what failed, what I learned
- [slides/die_tuersteher_folien.pdf](slides/die_tuersteher_folien.pdf): the three slides as presented (German; video frames replaced by placeholders)
- [README.md](README.md): the docs index (method, decisions, open questions); [lernsuite/README.md](lernsuite/README.md): the method explained in German

## Limits

- Bees hidden under other bees: 73 % (2123) and 83 % (2125) of arrivals end censored.
- Only one unseen setup (2125).
- Share error on the hand-clicked clips: −9 points (val), −14 (test 2123), +3 (test 2125).
- The first test found an uncalibrated rule at the entrance slit: track ends within 0.63 bee lengths of it counted as "entered the hive", hand-followed bees vanish at a median of 1.07. After the fix (1.5 bee lengths, decision 115) the test clips were scored again, so these test numbers are not a blind test. The first result stays on record in [results/test_results.md](results/test_results.md).

## README images

`docs/assets/` holds the hero (also the GitHub social preview), the survival curve and three sketches (pipeline and tracks into stays in the README, IoU above), each in a light and a dark version. The sketches are illustrations, not data. They use the portfolio palette and Geist, not the slide design system in `design/`.

```bash
.venv/bin/python docs/assets/make_assets.py              # redraw from docs/assets/km_curve.csv
.venv/bin/python docs/assets/make_assets.py --data data  # first recompute the curve from the final stays
```

The curve follows the rules of `50_share.py --final-test --variant C3 --tau 4.5` (arrivals longer than 0.25 s, lost or crowded ends censored) and reproduces the reported shares: 2123 0.770 (n 3,591), 2125 0.806 (n 538). The hero PNGs are rendered with headless Chrome.
