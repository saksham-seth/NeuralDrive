# Time to collision and the warning vs KITTI tracking ground truth

Generated 2026-12-22 07:38 UTC by `scripts/evaluate_kitti_ttc.py`. 21 training sequences, 7987 frames at 10 Hz (13.3 min). Label boxes as detections (no detector); `noisy` adds box-edge noise at the level the filters assume. Ground-truth TTC = nearest-corner range / closing speed (line fit over 0.7 s), constant velocity, as the pipeline estimates it.

## Vehicles: TTC error by ground-truth TTC

Closing objects (ground truth closing faster than 0.5 m/s). `agreed` = the TTC the warning uses (the later of range rate and box expansion, both required). Available = share of object-frames with an estimate; error = median |TTC - GT| / GT; bias = median signed (negative = early); within 25% of GT.

| Run | Cue | Objects | 0-2 s: avail / error / bias / ±25% | 2-4 s | 4-8 s |
|---|---|---|---|---|---|
| oracle | agreed | all | 89% / 10% / +7% / 73% (n=3425) | 75% / 14% / +13% / 65% (n=3499) | 47% / 17% / +11% / 60% (n=3132) |
| oracle | range_rate | all | 94% / 17% / +5% / 65% (n=3425) | 85% / 24% / +10% / 51% (n=3499) | 69% / 34% / -4% / 36% (n=3132) |
| oracle | box_expansion | all | 90% / 4% / +1% / 92% (n=3425) | 80% / 5% / +2% / 92% (n=3499) | 53% / 8% / +1% / 87% (n=3132) |
| oracle | agreed | in path | 97% / 14% / +1% / 73% (n=87) | 78% / 17% / +13% / 65% (n=225) | 47% / 15% / +1% / 73% (n=495) |
| oracle noisy | agreed | all | 88% / 15% / +11% / 68% (n=3426) | 75% / 20% / +16% / 58% (n=3501) | 45% / 25% / +15% / 50% (n=3130) |
| oracle noisy | range_rate | all | 94% / 18% / +5% / 62% (n=3426) | 85% / 26% / +8% / 48% (n=3501) | 68% / 38% / -4% / 32% (n=3130) |
| oracle noisy | box_expansion | all | 89% / 10% / +0% / 85% (n=3426) | 79% / 13% / +1% / 76% (n=3501) | 51% / 18% / -3% / 65% (n=3130) |
| oracle noisy | agreed | in path | 97% / 14% / +7% / 73% (n=87) | 78% / 20% / +17% / 55% (n=225) | 47% / 20% / -0% / 59% (n=495) |
| truefov_selfcal | agreed | all | 89% / 9% / +6% / 75% (n=3425) | 75% / 12% / +11% / 67% (n=3499) | 47% / 17% / +9% / 64% (n=3132) |
| truefov_selfcal | range_rate | all | 94% / 17% / +3% / 66% (n=3425) | 84% / 23% / +6% / 53% (n=3499) | 69% / 33% / -5% / 41% (n=3132) |
| truefov_selfcal | box_expansion | all | 90% / 4% / +1% / 92% (n=3425) | 80% / 5% / +2% / 92% (n=3499) | 53% / 8% / +1% / 87% (n=3132) |
| truefov_selfcal | agreed | in path | 97% / 14% / +1% / 70% (n=87) | 78% / 18% / +17% / 62% (n=225) | 47% / 16% / +1% / 69% (n=495) |
| truefov_selfcal noisy | agreed | all | 88% / 13% / +9% / 72% (n=3426) | 74% / 18% / +13% / 61% (n=3501) | 44% / 25% / +14% / 49% (n=3130) |
| truefov_selfcal noisy | range_rate | all | 93% / 19% / +2% / 63% (n=3426) | 84% / 25% / +3% / 51% (n=3501) | 67% / 36% / -7% / 34% (n=3130) |
| truefov_selfcal noisy | box_expansion | all | 89% / 10% / +0% / 85% (n=3426) | 79% / 13% / +1% / 76% (n=3501) | 51% / 18% / -3% / 65% (n=3130) |
| truefov_selfcal noisy | agreed | in path | 97% / 14% / +6% / 71% (n=87) | 78% / 21% / +18% / 55% (n=225) | 46% / 23% / -0% / 53% (n=495) |
| prior_selfcal | agreed | all | 89% / 8% / +6% / 77% (n=3425) | 75% / 12% / +10% / 69% (n=3499) | 47% / 16% / +9% / 65% (n=3132) |
| prior_selfcal | range_rate | all | 94% / 16% / +2% / 67% (n=3425) | 85% / 23% / +4% / 55% (n=3499) | 69% / 32% / -6% / 42% (n=3132) |
| prior_selfcal | box_expansion | all | 90% / 4% / +1% / 92% (n=3425) | 80% / 5% / +2% / 92% (n=3499) | 53% / 8% / +1% / 87% (n=3132) |
| prior_selfcal | agreed | in path | 97% / 14% / +1% / 70% (n=87) | 78% / 18% / +16% / 62% (n=225) | 46% / 15% / +1% / 72% (n=495) |
| prior_selfcal noisy | agreed | all | 88% / 13% / +9% / 73% (n=3426) | 74% / 18% / +13% / 61% (n=3501) | 44% / 25% / +14% / 50% (n=3130) |
| prior_selfcal noisy | range_rate | all | 93% / 18% / +1% / 64% (n=3426) | 84% / 25% / +1% / 50% (n=3501) | 67% / 36% / -8% / 35% (n=3130) |
| prior_selfcal noisy | box_expansion | all | 89% / 10% / +0% / 85% (n=3426) | 79% / 13% / +1% / 76% (n=3501) | 51% / 18% / -3% / 65% (n=3130) |
| prior_selfcal noisy | agreed | in path | 97% / 14% / +6% / 73% (n=87) | 78% / 22% / +18% / 54% (n=225) | 46% / 22% / -1% / 55% (n=495) |

Objects NOT closing (ground truth slower than 0.5 m/s, or opening): share of object-frames with a TTC <= 4 s, i.e. a spurious caution if in path.

| Run | Object-frames | agreed | range rate | box expansion |
|---|---|---|---|---|
| oracle | 4599 | 0% | 1% | 0% |
| oracle noisy | 4600 | 0% | 1% | 0% |
| truefov_selfcal | 4599 | 0% | 1% | 0% |
| truefov_selfcal noisy | 4600 | 0% | 1% | 0% |
| prior_selfcal | 4599 | 0% | 1% | 0% |
| prior_selfcal noisy | 4600 | 0% | 1% | 0% |

Closing-speed error (median |v - v_GT|, m/s) by ground-truth range; share with a speed:

| Run | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|
| oracle | 0.71 (90%) | 0.96 (96%) | 1.52 (97%) | 3.67 (94%) |
| oracle noisy | 0.89 (92%) | 1.05 (96%) | 1.58 (97%) | 3.75 (94%) |
| truefov_selfcal | 0.75 (90%) | 0.85 (96%) | 1.40 (97%) | 3.41 (94%) |
| truefov_selfcal noisy | 0.97 (92%) | 0.95 (96%) | 1.49 (97%) | 3.69 (94%) |
| prior_selfcal | 1.05 (91%) | 1.01 (96%) | 1.43 (97%) | 3.29 (94%) |
| prior_selfcal noisy | 1.17 (92%) | 1.13 (96%) | 1.50 (97%) | 3.48 (94%) |

## Pedestrians and cyclists: TTC error by ground-truth TTC

Closing objects (ground truth closing faster than 0.5 m/s). `agreed` = the TTC the warning uses (the later of range rate and box expansion, both required). Available = share of object-frames with an estimate; error = median |TTC - GT| / GT; bias = median signed (negative = early); within 25% of GT.

| Run | Cue | Objects | 0-2 s: avail / error / bias / ±25% | 2-4 s | 4-8 s |
|---|---|---|---|---|---|
| oracle | agreed | all | 91% / 6% / +4% / 85% (n=614) | 71% / 13% / +8% / 70% (n=1261) | 28% / 18% / +9% / 60% (n=1963) |
| oracle | range_rate | all | 96% / 10% / +1% / 84% (n=614) | 87% / 22% / +6% / 57% (n=1261) | 80% / 30% / -8% / 40% (n=1963) |
| oracle | box_expansion | all | 91% / 2% / +0% / 96% (n=614) | 72% / 4% / -0% / 98% (n=1261) | 30% / 7% / -5% / 96% (n=1963) |
| oracle | agreed | in path | 79% / 9% / +9% / 83% (n=29) | 64% / 10% / +3% / 77% (n=226) | 22% / 9% / +2% / 68% (n=682) |
| oracle noisy | agreed | all | 90% / 14% / +9% / 76% (n=613) | 68% / 19% / +11% / 62% (n=1261) | 30% / 22% / +1% / 54% (n=1964) |
| oracle noisy | range_rate | all | 96% / 14% / +1% / 76% (n=613) | 85% / 24% / +5% / 51% (n=1261) | 75% / 32% / -11% / 39% (n=1964) |
| oracle noisy | box_expansion | all | 91% / 12% / +1% / 83% (n=613) | 70% / 14% / -6% / 79% (n=1261) | 33% / 20% / -18% / 61% (n=1964) |
| oracle noisy | agreed | in path | 72% / 10% / +9% / 81% (n=29) | 65% / 16% / +5% / 69% (n=226) | 23% / 21% / -1% / 58% (n=682) |
| truefov_selfcal | agreed | all | 91% / 7% / +6% / 85% (n=614) | 70% / 9% / +5% / 73% (n=1261) | 28% / 12% / +0% / 73% (n=1963) |
| truefov_selfcal | range_rate | all | 96% / 13% / +4% / 77% (n=614) | 85% / 22% / -2% / 55% (n=1261) | 77% / 26% / -15% / 48% (n=1963) |
| truefov_selfcal | box_expansion | all | 91% / 2% / +0% / 96% (n=614) | 72% / 4% / -0% / 98% (n=1261) | 30% / 7% / -5% / 96% (n=1963) |
| truefov_selfcal | agreed | in path | 79% / 10% / +10% / 78% (n=29) | 62% / 7% / +1% / 81% (n=226) | 22% / 7% / -3% / 88% (n=682) |
| truefov_selfcal noisy | agreed | all | 90% / 14% / +7% / 76% (n=613) | 67% / 18% / +7% / 64% (n=1261) | 30% / 22% / -8% / 56% (n=1964) |
| truefov_selfcal noisy | range_rate | all | 95% / 18% / -1% / 66% (n=613) | 82% / 25% / -2% / 50% (n=1261) | 72% / 33% / -22% / 36% (n=1964) |
| truefov_selfcal noisy | box_expansion | all | 91% / 12% / +1% / 83% (n=613) | 70% / 14% / -6% / 79% (n=1261) | 33% / 20% / -18% / 61% (n=1964) |
| truefov_selfcal noisy | agreed | in path | 72% / 10% / +9% / 81% (n=29) | 63% / 17% / +1% / 67% (n=226) | 23% / 21% / -13% / 59% (n=682) |
| prior_selfcal | agreed | all | 91% / 7% / +6% / 86% (n=614) | 69% / 8% / +4% / 74% (n=1261) | 28% / 11% / +0% / 73% (n=1963) |
| prior_selfcal | range_rate | all | 96% / 13% / +4% / 79% (n=614) | 85% / 21% / -3% / 57% (n=1261) | 75% / 26% / -16% / 48% (n=1963) |
| prior_selfcal | box_expansion | all | 91% / 2% / +0% / 96% (n=614) | 72% / 4% / -0% / 98% (n=1261) | 30% / 7% / -5% / 96% (n=1963) |
| prior_selfcal | agreed | in path | 79% / 10% / +10% / 78% (n=29) | 61% / 5% / +0% / 84% (n=226) | 22% / 7% / -4% / 89% (n=682) |
| prior_selfcal noisy | agreed | all | 90% / 14% / +7% / 75% (n=613) | 66% / 18% / +6% / 65% (n=1261) | 30% / 21% / -8% / 58% (n=1964) |
| prior_selfcal noisy | range_rate | all | 95% / 18% / -2% / 66% (n=613) | 80% / 25% / -4% / 50% (n=1261) | 71% / 33% / -23% / 37% (n=1964) |
| prior_selfcal noisy | box_expansion | all | 91% / 12% / +1% / 83% (n=613) | 70% / 14% / -6% / 79% (n=1261) | 33% / 20% / -18% / 61% (n=1964) |
| prior_selfcal noisy | agreed | in path | 72% / 10% / +9% / 81% (n=29) | 63% / 16% / -0% / 69% (n=226) | 23% / 21% / -13% / 60% (n=682) |

Objects NOT closing (ground truth slower than 0.5 m/s, or opening): share of object-frames with a TTC <= 4 s, i.e. a spurious caution if in path.

| Run | Object-frames | agreed | range rate | box expansion |
|---|---|---|---|---|
| oracle | 2079 | 0% | 0% | 0% |
| oracle noisy | 2076 | 0% | 1% | 1% |
| truefov_selfcal | 2079 | 0% | 1% | 0% |
| truefov_selfcal noisy | 2076 | 1% | 2% | 1% |
| prior_selfcal | 2079 | 0% | 1% | 0% |
| prior_selfcal noisy | 2076 | 1% | 2% | 1% |

Closing-speed error (median |v - v_GT|, m/s) by ground-truth range; share with a speed:

| Run | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|
| oracle | 0.29 (95%) | 0.53 (97%) | 1.57 (95%) | 3.99 (94%) |
| oracle noisy | 0.51 (95%) | 0.74 (97%) | 1.84 (94%) | 3.78 (94%) |
| truefov_selfcal | 0.29 (95%) | 0.68 (97%) | 1.40 (94%) | 3.04 (94%) |
| truefov_selfcal noisy | 0.53 (95%) | 0.83 (97%) | 1.78 (94%) | 3.00 (94%) |
| prior_selfcal | 0.31 (95%) | 0.69 (97%) | 1.35 (94%) | 3.11 (94%) |
| prior_selfcal noisy | 0.52 (95%) | 0.84 (97%) | 1.72 (94%) | 2.81 (94%) |

## Collision warning vs the same rule on ground truth

Ground-truth warning episode = consecutive frames with an in-path object (|x| < 1.8 m) at ground-truth TTC <= 2.5 s. Hit = the pipeline shows 'warning' within the episode +- 0.5 s; delay = first pipeline warning - episode start. A pipeline warning episode is false if ground truth stays 'clear' over it +- 0.5 s ('at GT caution' if it reaches caution only).

Rule `agreed` is the shipped one; `range_rate_only` and `box_expansion_only` drive the same warning with one cue (ablation).

| Run | Rule | GT episodes | Hit | Median delay | Pipeline episodes | True | At GT caution | False | False / hour |
|---|---|---|---|---|---|---|---|---|---|
| oracle | agreed | 26 | 22 (85%) | +0.0 s | 18 | 15 | 1 | 2 | 9.0 |
| oracle noisy | agreed | 26 | 24 (92%) | -0.1 s | 27 | 17 | 5 | 5 | 22.5 |
| truefov_selfcal | agreed | 26 | 23 (88%) | -0.1 s | 23 | 15 | 3 | 5 | 22.5 |
| truefov_selfcal | range_rate_only | 26 | 24 (92%) | -0.5 s | 35 | 17 | 9 | 9 | 40.6 |
| truefov_selfcal | box_expansion_only | 26 | 23 (88%) | -0.5 s | 22 | 15 | 3 | 4 | 18.0 |
| truefov_selfcal noisy | agreed | 26 | 23 (88%) | -0.5 s | 32 | 16 | 5 | 11 | 49.6 |
| truefov_selfcal noisy | range_rate_only | 26 | 24 (92%) | -0.5 s | 47 | 17 | 12 | 18 | 81.1 |
| truefov_selfcal noisy | box_expansion_only | 26 | 23 (88%) | -0.5 s | 35 | 15 | 6 | 14 | 63.1 |
| prior_selfcal | agreed | 26 | 23 (88%) | -0.1 s | 20 | 15 | 2 | 3 | 13.5 |
| prior_selfcal noisy | agreed | 26 | 23 (88%) | -0.5 s | 34 | 16 | 4 | 14 | 63.1 |

Frame-level confusion of the shipped rule (rows ground truth, columns the level shown, after the 1 s hold), per run:

**oracle**

| GT \ shown | clear | caution | warning |
|---|---|---|---|
| clear | 7179 | 103 | 166 |
| caution | 182 | 106 | 50 |
| warning | 9 | 15 | 177 |

**oracle noisy**

| GT \ shown | clear | caution | warning |
|---|---|---|---|
| clear | 6965 | 224 | 259 |
| caution | 149 | 112 | 77 |
| warning | 10 | 7 | 184 |

**truefov_selfcal**

| GT \ shown | clear | caution | warning |
|---|---|---|---|
| clear | 6960 | 161 | 327 |
| caution | 142 | 110 | 86 |
| warning | 9 | 18 | 174 |

**truefov_selfcal noisy**

| GT \ shown | clear | caution | warning |
|---|---|---|---|
| clear | 6629 | 380 | 439 |
| caution | 110 | 107 | 121 |
| warning | 10 | 11 | 180 |

**prior_selfcal**

| GT \ shown | clear | caution | warning |
|---|---|---|---|
| clear | 7013 | 165 | 270 |
| caution | 143 | 119 | 76 |
| warning | 9 | 16 | 176 |

**prior_selfcal noisy**

| GT \ shown | clear | caution | warning |
|---|---|---|---|
| clear | 6678 | 325 | 445 |
| caution | 112 | 104 | 122 |
| warning | 10 | 9 | 182 |

## Notes

- sequence 0017: level (too few labels for a road plane)
