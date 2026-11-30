# Where on the board do bees stay? (whole recordings, frozen P1, tau 12 s)

`scripts/53_board_paths.py --final-test`, 26.11.2026. Dwell-weighted path points; slit band = the pipeline's `--hive-px` from the ROI's top edge; 95 % cluster bootstrap over sequences (B 1000, seed 0). Classes as on the demo counter card: passing = start and end seen, 0.25 s < t <= tau; lingering = reached tau ('≥' stays included); unknown = censored and shorter than tau.

| recording | class | n stays | dwell (h) | share of all dwell | median depth (0 slit, 1 front) [95 %] | in slit band [95 %] | out of and back into the hive |
|---|---|---|---|---|---|---|
| 2123 | passing | 3583 | 2.8 | 5 % | 0.14 [0.12, 0.14] | 58 % [55 %, 60 %] | 2368 (66 %) |
| 2123 | lingering | 4924 | 41.7 | 72 % | 0.49 [0.48, 0.49] | 4 % [4 %, 4 %] | 119 (2 %) |
| 2123 | unknown | 12353 | 13.3 | 23 % | 0.24 [0.23, 0.26] | 15 % [14 %, 15 %] | 0 (0 %) |
| 2125 | passing | 333 | 0.2 | 4 % | 0.17 [0.15, 0.18] | 23 % [16 %, 29 %] | 86 (26 %) |
| 2125 | lingering | 655 | 4.5 | 65 % | 0.34 [0.34, 0.35] | 1 % [1 %, 1 %] | 9 (1 %) |
| 2125 | unknown | 2225 | 2.2 | 31 % | 0.23 [0.23, 0.24] | 2 % [1 %, 3 %] | 0 (0 %) |

Lingering minus passing, share of dwell time in the slit band:
- 2123: -54 points [-56, -51] (slit band = 25 px = 13 % of the board depth)
- 2125: -22 points [-28, -16] (slit band = 37.5 px = 12 % of the board depth)

Where stays begin and end (counts):
- 2123 passing: start from_hive 2512, appeared 893, entered_board 178; end entered_hive 2604, lost 810, left_board 169
- 2123 lingering: start from_crowd 3749, appeared 668, from_hive 351, image_border 82, clip_start 40, entered_board 34; end into_crowd 3347, entered_hive 799, lost 617, image_border 76, clip_end 48, left_board 37
- 2125 passing: start appeared 221, from_hive 104, entered_board 8; end lost 192, entered_hive 133, left_board 8
- 2125 lingering: start from_crowd 431, appeared 123, image_border 68, from_hive 33; end into_crowd 401, lost 104, entered_hive 74, image_border 58, clip_end 18

How to read 'passing' (selection effect): a passing stay needs an observed end. By the stay protocol a take-off is one ('flew_off', decision 74), but the frozen pipeline cannot see take-offs (--fly-speed off, decision 87), so a predicted take-off ends as 'lost' (censored, decision 83) unless the track crosses the ROI line ('left_board'). Here 'lost' counts as flown off (--lost-ended): landed-and-left foragers enter 'passing', but so does every bee the tracker simply loses, so this is the upper bound of the passing class. The robust statements are the lingering map (most of all dwell time) and the tracking-free map of all detections. The slit band (the pipeline's --hive-px) cuts through the entrance row in 2123, so its shares depend on the band width; the median depth needs no threshold.

Caveats: a long stay cut into pieces in a crowd leaves pieces that are neither passing nor lingering (unknown), so crowds are under-represented in both stay maps; the map of all detections needs no tracking and is the check. Places, not behaviours. 2125 is one unseen setup and 80 % of its arrivals end censored.
