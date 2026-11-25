# Final tracker race on V1 (val)

Rule fixed beforehand (decision 92). Lingering F1 at τ 12 s, stays ≥ 0.25 s, click lag 15, bee scale; paired block bootstrap (3-s blocks, 2000 draws, seed 0): each difference compares the candidate with P1 on the same resampled video.

| candidate | lingering F1 [95 %] | Δ F1 vs P1 [paired 95 %] | share error | Δ abs. share error vs P1 [paired 95 %] | mostly tracked | verdict |
|---|---|---|---|---|---|---|
| P1: ByteTrack + tight stitching | 0.72 [0.51, 0.83] | – | +0.008 | – | 0.437 | reference |
| P1 + learned link model | 0.72 [0.52, 0.83] | +0.004 [+0.000, +0.014] | +0.011 | +0.003 [-0.007, +0.009] | 0.455 | tie on F1 and share: the simpler P1 wins |
| P1 + bee identity (seed 0) | 0.72 [0.53, 0.83] | +0.004 [+0.000, +0.018] | +0.007 | -0.001 [-0.012, +0.011] | 0.449 | tie on F1 and share: the simpler P1 wins |
| P1 + bee identity (seed 1) | 0.72 [0.51, 0.83] | +0.000 [+0.000, +0.000] | +0.004 | -0.004 [-0.015, +0.011] | 0.449 | tie on F1 and share: the simpler P1 wins |
| own centroid tracker + stitching | 0.59 [0.32, 0.70] | -0.131 [-0.197, -0.054] | -0.148 | +0.139 [-0.012, +0.175] | 0.437 | worse than P1 on lingering F1 |
| CoTracker3, point owns identity | 0.72 [0.49, 0.80] | +0.002 [-0.045, +0.101] | -0.083 | +0.075 [-0.052, +0.163] | 0.281 | tie on F1 and share: the simpler P1 wins |
| CoTracker3 as motion model | 0.70 [0.41, 0.81] | -0.022 [-0.102, -0.005] | -0.030 | +0.021 [-0.035, +0.086] | 0.299 | worse than P1 on lingering F1 |

**Winner: P1: ByteTrack + tight stitching**

