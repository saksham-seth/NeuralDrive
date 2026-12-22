# Time to collision and the warning vs KITTI tracking ground truth

Generated 2026-12-22 17:27 UTC by `scripts/evaluate_kitti_ttc.py`. 21 training sequences, 7987 frames at 10 Hz (13.3 min). Label boxes as detections (no detector); `noisy` adds box-edge noise at the level the filters assume. Ground-truth TTC = nearest-corner range / closing speed (line fit over 0.7 s), constant velocity, as the pipeline estimates it.

## Vehicles: TTC error by ground-truth TTC

Closing objects (ground truth closing faster than 0.5 m/s). `agreed` = the TTC the warning uses (the later of range rate and box expansion, both required). Available = share of object-frames with an estimate; error = median |TTC - GT| / GT; bias = median signed (negative = early); within 25% of GT.

| Run | Cue | Objects | 0-2 s: avail / error / bias / ±25% | 2-4 s | 4-8 s |
|---|---|---|---|---|---|
| oracle | agreed | all | 89% / 10% / +7% / 73% (n=3425) | 75% / 14% / +13% / 65% (n=3499) | 47% / 17% / +11% / 60% (n=3132) |
| oracle | range_rate | all | 94% / 17% / +5% / 65% (n=3425) | 85% / 24% / +10% / 51% (n=3499) | 69% / 34% / -4% / 36% (n=3132) |
| oracle | box_expansion | all | 90% / 4% / +1% / 92% (n=3425) | 80% / 5% / +2% / 92% (n=3499) | 53% / 8% / +1% / 87% (n=3132) |
| oracle | agreed | in path | 97% / 14% / +1% / 73% (n=87) | 78% / 17% / +13% / 65% (n=225) | 47% / 15% / +1% / 73% (n=495) |
| oracle noisy | agreed | all | 88% / 15% / +11% / 68% (n=3426) | 74% / 20% / +16% / 58% (n=3501) | 45% / 25% / +15% / 49% (n=3130) |
| oracle noisy | range_rate | all | 94% / 18% / +5% / 62% (n=3426) | 85% / 26% / +8% / 48% (n=3501) | 68% / 38% / -4% / 32% (n=3130) |
| oracle noisy | box_expansion | all | 89% / 10% / +0% / 85% (n=3426) | 79% / 13% / +1% / 76% (n=3501) | 51% / 18% / -4% / 64% (n=3130) |
| oracle noisy | agreed | in path | 97% / 14% / +7% / 73% (n=87) | 78% / 20% / +17% / 55% (n=225) | 47% / 20% / -0% / 59% (n=495) |
| truefov_selfcal | agreed | all | 88% / 9% / +6% / 74% (n=3425) | 76% / 12% / +10% / 67% (n=3499) | 47% / 16% / +9% / 62% (n=3132) |
| truefov_selfcal | range_rate | all | 94% / 17% / +3% / 65% (n=3425) | 85% / 22% / +6% / 54% (n=3499) | 70% / 32% / -3% / 42% (n=3132) |
| truefov_selfcal | box_expansion | all | 90% / 4% / +1% / 92% (n=3425) | 80% / 5% / +2% / 92% (n=3499) | 53% / 8% / +1% / 87% (n=3132) |
| truefov_selfcal | agreed | in path | 97% / 16% / +1% / 65% (n=87) | 78% / 21% / +19% / 55% (n=225) | 47% / 12% / +1% / 70% (n=495) |
| truefov_selfcal noisy | agreed | all | 88% / 14% / +10% / 71% (n=3426) | 75% / 20% / +14% / 58% (n=3501) | 45% / 26% / +14% / 49% (n=3130) |
| truefov_selfcal noisy | range_rate | all | 93% / 19% / +2% / 62% (n=3426) | 84% / 25% / +5% / 51% (n=3501) | 68% / 35% / -5% / 36% (n=3130) |
| truefov_selfcal noisy | box_expansion | all | 89% / 10% / +0% / 85% (n=3426) | 79% / 13% / +1% / 76% (n=3501) | 51% / 18% / -4% / 64% (n=3130) |
| truefov_selfcal noisy | agreed | in path | 97% / 14% / +6% / 70% (n=87) | 78% / 23% / +18% / 53% (n=225) | 46% / 23% / -4% / 54% (n=495) |
| prior_selfcal | agreed | all | 89% / 8% / +5% / 76% (n=3425) | 76% / 11% / +8% / 68% (n=3499) | 48% / 16% / +9% / 63% (n=3132) |
| prior_selfcal | range_rate | all | 94% / 17% / +1% / 65% (n=3425) | 86% / 22% / +4% / 55% (n=3499) | 70% / 31% / -5% / 43% (n=3132) |
| prior_selfcal | box_expansion | all | 90% / 4% / +1% / 92% (n=3425) | 80% / 5% / +2% / 92% (n=3499) | 53% / 8% / +1% / 87% (n=3132) |
| prior_selfcal | agreed | in path | 97% / 16% / +1% / 65% (n=87) | 78% / 20% / +19% / 56% (n=225) | 47% / 12% / +1% / 70% (n=495) |
| prior_selfcal noisy | agreed | all | 88% / 13% / +9% / 72% (n=3426) | 75% / 19% / +13% / 59% (n=3501) | 45% / 25% / +13% / 50% (n=3130) |
| prior_selfcal noisy | range_rate | all | 93% / 19% / -0% / 62% (n=3426) | 85% / 25% / +2% / 51% (n=3501) | 68% / 35% / -6% / 37% (n=3130) |
| prior_selfcal noisy | box_expansion | all | 89% / 10% / +0% / 85% (n=3426) | 79% / 13% / +1% / 76% (n=3501) | 51% / 18% / -4% / 64% (n=3130) |
| prior_selfcal noisy | agreed | in path | 97% / 14% / +6% / 71% (n=87) | 78% / 23% / +19% / 52% (n=225) | 46% / 22% / -4% / 55% (n=495) |

Objects NOT closing (ground truth slower than 0.5 m/s, or opening): share of object-frames with a TTC <= 4 s, i.e. a spurious caution if in path.

| Run | Object-frames | agreed | range rate | box expansion |
|---|---|---|---|---|
| oracle | 4599 | 0% | 1% | 0% |
| oracle noisy | 4599 | 0% | 1% | 0% |
| truefov_selfcal | 4599 | 0% | 1% | 0% |
| truefov_selfcal noisy | 4599 | 0% | 1% | 0% |
| prior_selfcal | 4599 | 0% | 1% | 0% |
| prior_selfcal noisy | 4599 | 0% | 1% | 0% |

Closing-speed error (median |v - v_GT|, m/s) by ground-truth range; share with a speed:

| Run | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|
| oracle | 0.71 (90%) | 0.96 (96%) | 1.52 (97%) | 3.67 (94%) |
| oracle noisy | 0.87 (92%) | 1.04 (96%) | 1.56 (97%) | 3.74 (94%) |
| truefov_selfcal | 0.83 (91%) | 0.82 (96%) | 1.34 (97%) | 3.41 (94%) |
| truefov_selfcal noisy | 0.97 (92%) | 0.93 (96%) | 1.44 (97%) | 3.58 (94%) |
| prior_selfcal | 1.04 (91%) | 1.02 (96%) | 1.34 (97%) | 3.28 (94%) |
| prior_selfcal noisy | 1.11 (92%) | 1.11 (96%) | 1.47 (97%) | 3.44 (94%) |

## Pedestrians and cyclists: TTC error by ground-truth TTC

Closing objects (ground truth closing faster than 0.5 m/s). `agreed` = the TTC the warning uses (the later of range rate and box expansion, both required). Available = share of object-frames with an estimate; error = median |TTC - GT| / GT; bias = median signed (negative = early); within 25% of GT.

| Run | Cue | Objects | 0-2 s: avail / error / bias / ±25% | 2-4 s | 4-8 s |
|---|---|---|---|---|---|
| oracle | agreed | all | 91% / 6% / +4% / 85% (n=666) | 71% / 12% / +7% / 72% (n=1377) | 28% / 19% / +8% / 60% (n=2006) |
| oracle | range_rate | all | 96% / 10% / +2% / 85% (n=666) | 87% / 20% / +4% / 60% (n=1377) | 80% / 30% / -8% / 41% (n=2006) |
| oracle | box_expansion | all | 91% / 3% / +0% / 95% (n=666) | 72% / 3% / -1% / 98% (n=1377) | 30% / 7% / -5% / 95% (n=2006) |
| oracle | agreed | in path | 79% / 9% / +9% / 83% (n=29) | 64% / 10% / +3% / 77% (n=226) | 22% / 9% / +2% / 68% (n=682) |
| oracle noisy | agreed | all | 91% / 16% / +13% / 71% (n=665) | 68% / 19% / +11% / 61% (n=1376) | 31% / 23% / +2% / 53% (n=2004) |
| oracle noisy | range_rate | all | 96% / 14% / +4% / 76% (n=665) | 84% / 24% / +5% / 51% (n=1376) | 76% / 32% / -11% / 38% (n=2004) |
| oracle noisy | box_expansion | all | 92% / 11% / +3% / 81% (n=665) | 69% / 14% / -6% / 78% (n=1376) | 33% / 20% / -17% / 60% (n=2004) |
| oracle noisy | agreed | in path | 83% / 12% / +12% / 62% (n=29) | 62% / 17% / +6% / 66% (n=226) | 25% / 22% / -5% / 55% (n=681) |
| truefov_selfcal | agreed | all | 91% / 6% / +4% / 84% (n=666) | 71% / 8% / +4% / 73% (n=1377) | 28% / 12% / -2% / 75% (n=2006) |
| truefov_selfcal | range_rate | all | 96% / 12% / +3% / 77% (n=666) | 86% / 21% / -2% / 56% (n=1377) | 78% / 26% / -17% / 48% (n=2006) |
| truefov_selfcal | box_expansion | all | 91% / 3% / +0% / 95% (n=666) | 72% / 3% / -1% / 98% (n=1377) | 30% / 7% / -5% / 95% (n=2006) |
| truefov_selfcal | agreed | in path | 79% / 6% / +6% / 78% (n=29) | 62% / 8% / +1% / 80% (n=226) | 22% / 7% / -5% / 88% (n=682) |
| truefov_selfcal noisy | agreed | all | 91% / 14% / +10% / 69% (n=665) | 67% / 19% / +8% / 62% (n=1376) | 31% / 21% / -7% / 57% (n=2004) |
| truefov_selfcal noisy | range_rate | all | 96% / 17% / +2% / 67% (n=665) | 81% / 25% / +1% / 51% (n=1376) | 73% / 33% / -22% / 35% (n=2004) |
| truefov_selfcal noisy | box_expansion | all | 92% / 11% / +3% / 81% (n=665) | 69% / 14% / -6% / 78% (n=1376) | 33% / 20% / -17% / 60% (n=2004) |
| truefov_selfcal noisy | agreed | in path | 83% / 13% / +13% / 62% (n=29) | 61% / 21% / +2% / 63% (n=226) | 25% / 21% / -13% / 57% (n=681) |
| prior_selfcal | agreed | all | 91% / 5% / +4% / 85% (n=666) | 70% / 8% / +4% / 74% (n=1377) | 28% / 11% / -2% / 75% (n=2006) |
| prior_selfcal | range_rate | all | 96% / 11% / +2% / 78% (n=666) | 86% / 20% / -3% / 58% (n=1377) | 75% / 26% / -18% / 48% (n=2006) |
| prior_selfcal | box_expansion | all | 91% / 3% / +0% / 95% (n=666) | 72% / 3% / -1% / 98% (n=1377) | 30% / 7% / -5% / 95% (n=2006) |
| prior_selfcal | agreed | in path | 79% / 6% / +6% / 78% (n=29) | 61% / 7% / +0% / 83% (n=226) | 22% / 7% / -5% / 89% (n=682) |
| prior_selfcal noisy | agreed | all | 91% / 14% / +9% / 69% (n=665) | 67% / 19% / +7% / 63% (n=1376) | 30% / 21% / -8% / 58% (n=2004) |
| prior_selfcal noisy | range_rate | all | 96% / 16% / +1% / 67% (n=665) | 81% / 25% / -2% / 51% (n=1376) | 71% / 32% / -23% / 37% (n=2004) |
| prior_selfcal noisy | box_expansion | all | 92% / 11% / +3% / 81% (n=665) | 69% / 14% / -6% / 78% (n=1376) | 33% / 20% / -17% / 60% (n=2004) |
| prior_selfcal noisy | agreed | in path | 83% / 14% / +14% / 62% (n=29) | 61% / 19% / +1% / 63% (n=226) | 25% / 21% / -13% / 58% (n=681) |

Objects NOT closing (ground truth slower than 0.5 m/s, or opening): share of object-frames with a TTC <= 4 s, i.e. a spurious caution if in path.

| Run | Object-frames | agreed | range rate | box expansion |
|---|---|---|---|---|
| oracle | 2079 | 0% | 0% | 0% |
| oracle noisy | 2078 | 1% | 2% | 1% |
| truefov_selfcal | 2079 | 0% | 1% | 0% |
| truefov_selfcal noisy | 2078 | 1% | 3% | 1% |
| prior_selfcal | 2079 | 0% | 1% | 0% |
| prior_selfcal noisy | 2078 | 1% | 2% | 1% |

Closing-speed error (median |v - v_GT|, m/s) by ground-truth range; share with a speed:

| Run | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|
| oracle | 0.29 (95%) | 0.53 (97%) | 1.58 (95%) | 3.99 (94%) |
| oracle noisy | 0.51 (95%) | 0.77 (97%) | 1.86 (94%) | 3.78 (94%) |
| truefov_selfcal | 0.33 (95%) | 0.75 (97%) | 1.45 (94%) | 3.53 (94%) |
| truefov_selfcal noisy | 0.54 (95%) | 0.95 (97%) | 1.87 (94%) | 3.30 (94%) |
| prior_selfcal | 0.33 (95%) | 0.77 (97%) | 1.35 (94%) | 3.46 (94%) |
| prior_selfcal noisy | 0.55 (95%) | 0.94 (97%) | 1.71 (94%) | 2.92 (94%) |

## Collision warning vs the same rule on ground truth

Ground-truth warning episode = consecutive frames with an in-path object (|x| < 1.8 m) at ground-truth TTC <= 2.5 s that does not only cross the lane (at its present sideways speed its centre is still within 3.2 m by then). In brackets: the same with crossing objects counted too. Hit = the pipeline shows 'warning' within the episode +- 0.5 s; delay = first pipeline warning - episode start. A pipeline warning episode is false if ground truth stays 'clear' over it +- 0.5 s ('at GT caution' if it reaches caution only).

Rule `agreed` is the shipped one; `range_rate_only` and `box_expansion_only` drive the same warning with one cue (ablation).

| Run | Rule | GT episodes | Hit | Median delay | Pipeline episodes | True | At GT caution | False | False / hour |
|---|---|---|---|---|---|---|---|---|---|
| oracle | agreed | 12 (26) | 11 (14) | +0.0 s | 16 | 11 | 2 | 3 | 13.5 |
| oracle noisy | agreed | 12 (26) | 11 (14) | -0.1 s | 23 | 10 | 4 | 9 | 40.6 |
| truefov_selfcal | agreed | 12 (26) | 11 (15) | -0.1 s | 22 | 11 | 2 | 9 | 40.6 |
| truefov_selfcal | range_rate_only | 12 (26) | 12 (16) | -0.4 s | 28 | 12 | 1 | 15 | 67.6 |
| truefov_selfcal | box_expansion_only | 12 (26) | 11 (15) | -0.5 s | 21 | 11 | 2 | 8 | 36.1 |
| truefov_selfcal noisy | agreed | 12 (26) | 11 (15) | -0.1 s | 32 | 10 | 4 | 18 | 81.1 |
| truefov_selfcal noisy | range_rate_only | 12 (26) | 11 (15) | -0.5 s | 43 | 11 | 5 | 27 | 121.7 |
| truefov_selfcal noisy | box_expansion_only | 12 (26) | 11 (15) | -0.5 s | 36 | 10 | 5 | 21 | 94.7 |
| prior_selfcal | agreed | 12 (26) | 11 (15) | -0.1 s | 21 | 11 | 2 | 8 | 36.1 |
| prior_selfcal noisy | agreed | 12 (26) | 11 (15) | -0.1 s | 34 | 10 | 4 | 20 | 90.1 |

Frame-level confusion of the shipped rule (rows ground truth, columns the level shown, after the 1 s hold), per run:

**oracle**

| GT \ shown | clear | caution | warning |
|---|---|---|---|
| clear | 7437 | 97 | 200 |
| caution | 62 | 70 | 12 |
| warning | 4 | 9 | 96 |

**oracle noisy**

| GT \ shown | clear | caution | warning |
|---|---|---|---|
| clear | 7216 | 230 | 288 |
| caution | 57 | 53 | 34 |
| warning | 4 | 5 | 100 |

**truefov_selfcal**

| GT \ shown | clear | caution | warning |
|---|---|---|---|
| clear | 7137 | 177 | 420 |
| caution | 54 | 63 | 27 |
| warning | 4 | 12 | 93 |

**truefov_selfcal noisy**

| GT \ shown | clear | caution | warning |
|---|---|---|---|
| clear | 6809 | 344 | 581 |
| caution | 37 | 60 | 47 |
| warning | 4 | 10 | 95 |

**prior_selfcal**

| GT \ shown | clear | caution | warning |
|---|---|---|---|
| clear | 7206 | 164 | 364 |
| caution | 57 | 60 | 27 |
| warning | 4 | 11 | 94 |

**prior_selfcal noisy**

| GT \ shown | clear | caution | warning |
|---|---|---|---|
| clear | 6881 | 275 | 578 |
| caution | 41 | 54 | 49 |
| warning | 4 | 8 | 97 |

## Notes

- sequence 0017: level (too few labels for a road plane)
