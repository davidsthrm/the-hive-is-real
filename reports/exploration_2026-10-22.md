# Data exploration – 22.10.2026

Source: 96 contact sheets (`03_extract_frames.py --sheets-only --step 300`), 6 frames per sequence (every 5 s), 576 sampled frames in total.
Measurements: mean brightness per frame; camera shift via phase correlation against a reference frame of the same recording (full-resolution pixels). Raw numbers: `sheet_stats.csv`.

## Completeness
- 96/96 videos downloaded (75 × rec 2123, 21 × rec 2125), 96/96 contact sheets.
- Every video: 1800 frames, 59.94 fps, 1080 × 1920 (portrait).

## Recording 2123 (75 sequences, 37.5 min)
- **Camera stable:** shift vs. first frame median 0.2 px, max 0.7 px.
- **Light changes:** mean brightness 127 → about 145 (around seq 045) → about 135. Roughly seq 015–035 (first ~10 min): direct sun, hard shadows moving across hive and board. From about seq 036: more even light.
- Overview: `mosaic_rec2123.jpg` (first frame of every sequence).

## Recording 2125 (21 sequences, 10.5 min)
- **Camera being adjusted at the start:** seq 000 frames 0 and 300 have a different framing (board higher and tilted). From frame 600 (10 s) on, the framing matches the rest. → Exclude rec 2125 seq 000 frames 0–600 (first 10 s).
- **Small offset later:** from seq 014 between 5 s and 10 s (about 7.5 min into the recording) a constant shift of about 5–6 px, stable until the end. → ROI needs a margin of about ±10 px, or a separate ROI from seq 014 on.
- Otherwise stable: seq 001–013 median 0.8 px.
- Light: overcast, even, mean brightness 116–122.
- Overview: `mosaic_rec2125.jpg`.

## Between the recordings
- Different setups: 2123 natural-wood/orange hive in sunshine; 2125 red-painted hive, overcast, different framing and board position.

## Consequences
- One ROI per recording (2125 with ±10 px margin).
- Exclude the first 10 s of rec 2125 seq 000.
- Light and shadow vary within 2123: training and test data must cover both the sunny/shadow phase and the even phase, otherwise the test does not reflect the variation.
- Crowding cannot be judged reliably from thumbnails; check on full-resolution crops of the landing board in Phase 2.
