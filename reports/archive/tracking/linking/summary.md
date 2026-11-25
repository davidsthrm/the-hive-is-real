# Learned linking on V1 (val)

P1 reference: mostly tracked 0.437, F1 0.76, share error -0.02 (adopt only if > +0.04 without hurting the share; decision 84).

| setting | mostly tracked | F1 [95 %] | precision | share error | predicted stays |
|---|---|---|---|---|---|
| P1 + link_lr_v1, p_min 0.3 | 0.377 | 0.61 [0.53, 0.69] | 0.61 | -0.02 | 388 |
| P1 + link_lr_v1, p_min 0.5 | 0.419 | 0.67 [0.59, 0.74] | 0.67 | -0.02 | 429 |
| P1 + link_lr_v1, p_min 0.7 | 0.413 | 0.67 [0.60, 0.74] | 0.68 | -0.00 | 480 |
