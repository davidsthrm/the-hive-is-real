# Tracker x censoring grid on V1 (val, detector v1 = y26s_l12_n40_s0, tau 10 s provisional)

GT: 167 stays, 118 end-censored (mostly cut by the 30 s window); true KM share S(tau) 0.89 [0.84, 0.94] on 20 fully observed stays; naive true share 0.60.
Intervals: cluster bootstrap over stays of one 30 s clip (optimistic). Script: scripts/36b_tracker_grid.py.

| tracker | predicted stays | per GT stay | fragmentation median | mostly tracked | tIoU >= 0.5 | |dwell err| median s (n) | F1 lingering [95 %] | KM share: all censored [95 %] | crowd censored | none censored | KM events (all / none) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ByteTrack | 1786 | 10.7 | 20 | 26% | 57% | 1.42 (19) | 0.68 [0.59, 0.76] | 0.78 [0.74, 0.81] | 0.75 [0.71, 0.79] | 0.08 [0.06, 0.09] | 199 / 1565 |
| ByteTrack strict | 813 | 4.9 | 7 | 26% | 51% | 0.87 (17) | 0.57 [0.49, 0.65] | 0.87 [0.83, 0.90] | 0.82 [0.78, 0.86] | 0.19 [0.16, 0.22] | 58 / 632 |
| OC-SORT | 1854 | 11.1 | 19 | 26% | 54% | 1.12 (19) | 0.64 [0.55, 0.71] | 0.76 [0.72, 0.79] | 0.72 [0.68, 0.75] | 0.08 [0.07, 0.10] | 223 / 1633 |
| OC-SORT + low-score pass | 1867 | 11.2 | 20 | 25% | 49% | 1.42 (19) | 0.61 [0.52, 0.69] | 0.75 [0.72, 0.79] | 0.72 [0.68, 0.76] | 0.08 [0.07, 0.09] | 219 / 1644 |
| OC-SORT strict | 902 | 5.4 | 8 | 25% | 50% | 1.08 (17) | 0.52 [0.42, 0.60] | 0.87 [0.83, 0.90] | 0.82 [0.78, 0.86] | 0.16 [0.14, 0.19] | 64 / 719 |
| BoT-SORT | 1706 | 10.2 | 18 | 29% | 57% | 1.42 (19) | 0.66 [0.58, 0.74] | 0.76 [0.72, 0.80] | 0.73 [0.68, 0.77] | 0.08 [0.07, 0.10] | 188 / 1488 |
| BoT-SORT strict | 778 | 4.7 | 7 | 31% | 54% | 1.62 (18) | 0.63 [0.55, 0.70] | 0.86 [0.82, 0.90] | 0.82 [0.77, 0.86] | 0.21 [0.18, 0.24] | 52 / 596 |
| TrackTrack | 679 | 4.1 | 6 | 24% | 56% | 0.87 (19) | 0.60 [0.51, 0.68] | 0.89 [0.85, 0.93] | 0.82 [0.78, 0.86] | 0.20 [0.17, 0.24] | 42 / 513 |
| TrackTrack rebind | 594 | 3.6 | 5 | 25% | 51% | 0.89 (18) | 0.60 [0.51, 0.67] | 0.92 [0.89, 0.94] | 0.84 [0.81, 0.88] | 0.26 [0.23, 0.31] | 32 / 424 |
