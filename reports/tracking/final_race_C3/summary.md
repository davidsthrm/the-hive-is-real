# Final tracker race on V1 (val)

Rule fixed beforehand (decision 92). Lingering F1 at τ 4.5 s, stays ≥ 0.25 s, click lag 15, bee scale; paired block bootstrap (3-s blocks, 2000 draws, seed 0): each difference compares the candidate with P1 on the same resampled video. Share error = km_known_diff; extra stay arguments: `--frag-gap-s 1 --frag-dist 40 --hive-px 60 --front-px 40`.

| candidate | lingering F1 [95 %] | Δ F1 vs P1 [paired 95 %] | share error | Δ abs. share error vs P1 [paired 95 %] | mostly tracked | verdict |
|---|---|---|---|---|---|---|
| P1: ByteTrack + tight stitching | 0.69 [0.46, 0.82] | – | -0.092 | – | 0.395 | reference |
| P1 + learned link model | 0.69 [0.48, 0.82] | +0.004 [-0.007, +0.030] | -0.096 | +0.003 [+0.000, +0.013] | 0.401 | tie on F1 and share: the simpler P1 wins |
| P1 + bee identity (seed 0) | 0.69 [0.48, 0.82] | +0.002 [-0.009, +0.030] | -0.095 | +0.003 [-0.003, +0.012] | 0.401 | tie on F1 and share: the simpler P1 wins |
| P1 + bee identity (seed 1) | 0.69 [0.48, 0.82] | +0.002 [-0.009, +0.030] | -0.095 | +0.003 [-0.003, +0.012] | 0.401 | tie on F1 and share: the simpler P1 wins |
| own centroid tracker + stitching | 0.62 [0.45, 0.74] | -0.069 [-0.106, +0.012] | -0.097 | +0.005 [-0.140, +0.163] | 0.437 | tie on F1 and share: the simpler P1 wins |
| CoTracker3, point owns identity | 0.69 [0.49, 0.80] | +0.003 [-0.055, +0.082] | -0.098 | +0.005 [-0.118, +0.114] | 0.281 | tie on F1 and share: the simpler P1 wins |
| CoTracker3 as motion model | 0.72 [0.50, 0.85] | +0.035 [+0.002, +0.069] | -0.159 | +0.067 [-0.105, +0.260] | 0.299 | beats P1 on lingering F1 |
| ByteTrack default (settings of the search) + tight stitching | 0.67 [0.47, 0.79] | -0.011 [-0.067, +0.059] | -0.129 | +0.037 [-0.108, +0.150] | 0.377 | tie on F1 and share: the simpler P1 wins |
| BoT-SORT (settings of the search) + tight stitching | 0.64 [0.45, 0.77] | -0.047 [-0.073, -0.000] | -0.204 | +0.111 [-0.002, +0.222] | 0.347 | worse than P1 on lingering F1 |
| OC-SORT (settings of the search) + tight stitching | 0.63 [0.44, 0.76] | -0.057 [-0.093, -0.003] | -0.216 | +0.124 [+0.025, +0.206] | 0.317 | worse than P1 on lingering F1 |
| TrackTrack (settings of the search) + tight stitching | 0.71 [0.52, 0.82] | +0.022 [-0.057, +0.109] | -0.184 | +0.092 [-0.025, +0.218] | 0.407 | tie on F1 and share: the simpler P1 wins |

**Winner: CoTracker3 as motion model**

