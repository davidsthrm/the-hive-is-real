# Human vs. human and model vs. human by crowding (V1, val)

Script `scripts/36o_human_reference.py`. Hidden per bee = share of its frames with no detection of its own and another clicked bee within 40 px (as scripts/36l_failure_modes.py, groups as there). Mostly tracked = matched stay covers >= 80 %; verdict F1 at tau' (positive = longer than tau'), GT stays of the group and their matched predictions only (unmatched predicted pieces left out: slightly optimistic). Bootstrap over bees, B 2000. Reference = pass 1 (V1).

## V1 0-10 s, tau' 5 s (127 bees; rarely / sometimes / often hidden: 57 / 47 / 23 by hidden share)

| comparison | group | n | mostly tracked [95 %] | verdict F1 [95 %] (decidable) |
|---|---|---|---|---|
| human vs. human (V1b vs. V1) | all | 127 | 0.86 [0.80, 0.91] | 0.97 [0.94, 0.99] (95) |
| human vs. human (V1b vs. V1) | rarely hidden (< 5 %) | 57 | 0.95 [0.88, 1.00] | 0.99 [0.96, 1.00] (46) |
| human vs. human (V1b vs. V1) | sometimes (5-25 %) | 47 | 0.85 [0.74, 0.94] | 0.94 [0.86, 0.99] (36) |
| human vs. human (V1b vs. V1) | often (>= 25 %) | 23 | 0.65 [0.48, 0.83] | 0.96 [0.84, 1.00] (13) |
| model P1 vs. human (V1) | all | 127 | 0.52 [0.43, 0.61] | 0.83 [0.76, 0.89] (95) |
| model P1 vs. human (V1) | rarely hidden (< 5 %) | 57 | 0.72 [0.61, 0.84] | 0.90 [0.84, 0.97] (46) |
| model P1 vs. human (V1) | sometimes (5-25 %) | 47 | 0.40 [0.28, 0.55] | 0.78 [0.64, 0.89] (36) |
| model P1 vs. human (V1) | often (>= 25 %) | 23 | 0.26 [0.09, 0.43] | 0.67 [0.33, 0.88] (13) |

human, start types (reference -> other), both observed in the window: from_hive -> from_hive 10; climbed_on_front -> climbed_on_front 1; landed -> landed 1

human, end types (reference -> other), both observed in the window: entered_hive -> entered_hive 6; flew_off -> flew_off 2

model, start types (reference -> other), both observed in the window: from_hive -> appeared 3; climbed_on_front -> appeared 1; landed -> entered_board 1

model, end types (reference -> other), both observed in the window: entered_hive -> entered_hive 3

## V1 0-30 s, tau' 12 s (167 bees; rarely / sometimes / often hidden: 57 / 91 / 19 by hidden share)

| comparison | group | n | mostly tracked [95 %] | verdict F1 [95 %] (decidable) |
|---|---|---|---|---|
| model P1 vs. human (V1) | all | 167 | 0.44 [0.37, 0.52] | 0.80 [0.73, 0.87] (109) |
| model P1 vs. human (V1) | rarely hidden (< 5 %) | 57 | 0.60 [0.47, 0.72] | 0.91 [0.83, 0.97] (37) |
| model P1 vs. human (V1) | sometimes (5-25 %) | 91 | 0.41 [0.31, 0.51] | 0.72 [0.61, 0.82] (64) |
| model P1 vs. human (V1) | often (>= 25 %) | 19 | 0.16 [0.00, 0.32] | 0.75 [0.00, 1.00] (8) |

Where the two hand passes disagree (0-10 s; not mostly tracked by each other): 18 of 127 bees; their mean share of frames hidden 0.32 against 0.09 for the bees both passes agree on.
