# Where on the board do bees stay? (whole recordings, frozen P1, tau 12 s)

`scripts/53_board_paths.py --final-test`, 26.11.2026. Dwell-weighted path points; slit band = the pipeline's `--hive-px` from the ROI's top edge; 95 % cluster bootstrap over sequences (B 1000, seed 0). Classes as on the demo counter card: passing = start and end seen, 0.25 s < t <= tau; lingering = reached tau ('≥' stays included); unknown = censored and shorter than tau.

| recording | class | n stays | dwell (h) | share of all dwell | median depth (0 slit, 1 front) [95 %] | in slit band [95 %] | out of and back into the hive |
|---|---|---|---|---|---|---|
| 2123 | passing | 2773 | 2.2 | 4 % | 0.12 [0.12, 0.12] | 73 % [71 %, 75 %] | 2368 (85 %) |
| 2123 | lingering | 4924 | 41.7 | 72 % | 0.49 [0.48, 0.49] | 4 % [4 %, 4 %] | 119 (2 %) |
| 2123 | unknown | 13163 | 13.9 | 24 % | 0.26 [0.24, 0.26] | 14 % [14 %, 15 %] | 0 (0 %) |
| 2125 | passing | 141 | 0.1 | 2 % | 0.12 [0.10, 0.14] | 46 % [36 %, 57 %] | 86 (61 %) |
| 2125 | lingering | 655 | 4.5 | 65 % | 0.34 [0.34, 0.35] | 1 % [1 %, 1 %] | 9 (1 %) |
| 2125 | unknown | 2417 | 2.3 | 33 % | 0.23 [0.23, 0.26] | 2 % [1 %, 2 %] | 0 (0 %) |

Lingering minus passing, share of dwell time in the slit band:
- 2123: -69 points [-71, -67] (slit band = 25 px = 13 % of the board depth; all detections: 8 % in the band, n 1192464)
- 2125: -45 points [-56, -35] (slit band = 37.5 px = 12 % of the board depth; all detections: 2 % in the band, n 140778)

Where stays begin and end (counts):
- 2123 passing: start from_hive 2457, entered_board 162, appeared 154; end entered_hive 2604, left_board 169
- 2123 lingering: start from_crowd 3749, appeared 668, from_hive 351, image_border 82, clip_start 40, entered_board 34; end into_crowd 3347, entered_hive 799, lost 617, image_border 76, clip_end 48, left_board 37
- 2125 passing: start from_hive 93, appeared 41, entered_board 7; end entered_hive 133, left_board 8
- 2125 lingering: start from_crowd 431, appeared 123, image_border 68, from_hive 33; end into_crowd 401, lost 104, entered_hive 74, image_border 58, clip_end 18

How to read 'passing' (selection effect): a passing stay needs an observed end. By the stay protocol a take-off is one ('flew_off', decision 74), but the frozen pipeline cannot see take-offs (--fly-speed off, decision 87), so a predicted take-off ends as 'lost' (censored, decision 83) unless the track crosses the ROI line ('left_board'). So foragers that land and fly off again rarely reach this class (see --lost-ended); what remains is mostly bees that come out of the slit and go straight back in (column 'out of and back into the hive'), and the passing map shows the entrance row largely by construction. The robust statements are the lingering map (most of all dwell time) and the tracking-free map of all detections. The slit band (the pipeline's --hive-px) cuts through the entrance row in 2123, so its shares depend on the band width; the median depth needs no threshold.

Caveats: a long stay cut into pieces in a crowd leaves pieces that are neither passing nor lingering (unknown), so crowds are under-represented in both stay maps; the map of all detections needs no tracking and is the check. Places, not behaviours. 2125 is one unseen setup and 80 % of its arrivals end censored.
