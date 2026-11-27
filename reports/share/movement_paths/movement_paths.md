# How bees move during a stay (hand-clicked paths, 2123: V1 val + TR01-TR03 train)

`scripts/56_movement_paths.py`; 424 hand stays longer than 0.25 s; 1 bee length = 40 px; tau 12 s (frozen). Medians with a bootstrap 95 % interval over stays. Descriptive only (how far, how fast), no movement types.

| measure | passing | lingering | unknown (censored < tau) |
|---|---|---|---|
| stay (s) | 5.27 [4.87, 7.17] (n 18) | 29.70 [26.25, 33.35] (n 104) | 9.99 [9.99, 9.99] (n 302) |
| path length (bee lengths) | 3.29 [1.44, 4.45] (n 18) | 12.48 [10.77, 14.40] (n 104) | 3.13 [2.85, 3.55] (n 302) |
| net displacement (bee lengths) | 0.54 [0.32, 2.79] (n 18) | 3.12 [2.56, 3.63] (n 104) | 1.65 [1.49, 1.99] (n 302) |
| straightness (net / path) | 0.61 [0.08, 0.88] (n 14) | 0.31 [0.25, 0.37] (n 103) | 0.64 [0.59, 0.69] (n 261) |
| median speed (bee lengths / s) | 0.34 [0.15, 0.48] (n 18) | 0.26 [0.15, 0.30] (n 104) | 0.30 [0.26, 0.32] (n 302) |
| share of time moving | 0.38 [0.23, 0.47] (n 18) | 0.25 [0.20, 0.35] (n 104) | 0.31 [0.28, 0.33] (n 302) |
| depth at start (0 slit, 1 front) | 0.22 [0.20, 0.25] (n 18) | 0.44 [0.35, 0.58] (n 104) | 0.43 [0.40, 0.49] (n 302) |
| depth at end | 0.23 [0.18, 0.47] (n 18) | 0.24 [0.22, 0.26] (n 104) | 0.35 [0.31, 0.42] (n 302) |

Where stays start and end (counts):
- passing: start from_hive 14, landed 3, climbed_on_front 1; end entered_hive 13, flew_off 4, walked_off_front 1
- lingering: start clip_start 64, from_hive 16, climbed_on_front 12, from_crowd 12; end entered_hive 36, into_crowd 36, clip_end 17, walked_off_front 10, flew_off 2, lost 2, image_border 1

Caveats: hand clicks jitter by a few px (path length and speed of sitting bees slightly overestimated); TR windows end at 10 s, so their long stays are censored and counted as lingering only if seen > 12 s (V1 is followed to the end); one recording (2123), selected clips (V1 crowded, TR windows start with bees on the board).
