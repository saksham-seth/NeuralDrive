# Time to collision and the warning vs KITTI tracking ground truth

Generated 2026-12-22 18:49 UTC by `scripts/evaluate_kitti_ttc.py`. 21 training sequences, 7987 frames at 10 Hz (13.3 min). Label boxes as detections (no detector); `noisy` adds box-edge noise at the level the filters assume. Ground-truth TTC = nearest-corner range / closing speed (line fit over 0.7 s), constant velocity, as the pipeline estimates it.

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
| truefov_selfcal | agreed | all | 89% / 8% / +5% / 78% (n=3425) | 77% / 10% / +8% / 71% (n=3499) | 51% / 15% / +7% / 69% (n=3132) |
| truefov_selfcal | range_rate | all | 94% / 15% / +1% / 71% (n=3425) | 87% / 19% / +6% / 61% (n=3499) | 75% / 25% / -2% / 50% (n=3132) |
| truefov_selfcal | box_expansion | all | 90% / 4% / +1% / 92% (n=3425) | 80% / 5% / +2% / 92% (n=3499) | 53% / 8% / +1% / 87% (n=3132) |
| truefov_selfcal | agreed | in path | 97% / 11% / +1% / 75% (n=87) | 81% / 16% / +13% / 58% (n=225) | 49% / 14% / +0% / 73% (n=495) |
| truefov_selfcal noisy | agreed | all | 88% / 12% / +8% / 73% (n=3426) | 75% / 18% / +12% / 62% (n=3501) | 47% / 23% / +10% / 54% (n=3130) |
| truefov_selfcal noisy | range_rate | all | 93% / 16% / +0% / 67% (n=3426) | 85% / 21% / +5% / 58% (n=3501) | 73% / 30% / -0% / 43% (n=3130) |
| truefov_selfcal noisy | box_expansion | all | 89% / 10% / +0% / 85% (n=3426) | 79% / 13% / +1% / 76% (n=3501) | 51% / 18% / -4% / 64% (n=3130) |
| truefov_selfcal noisy | agreed | in path | 97% / 13% / +5% / 75% (n=87) | 82% / 18% / +16% / 57% (n=225) | 48% / 19% / -5% / 58% (n=495) |
| prior_selfcal | agreed | all | 89% / 7% / +4% / 80% (n=3425) | 77% / 10% / +7% / 73% (n=3499) | 51% / 14% / +7% / 69% (n=3132) |
| prior_selfcal | range_rate | all | 94% / 14% / -0% / 72% (n=3425) | 87% / 18% / +3% / 62% (n=3499) | 75% / 25% / -4% / 51% (n=3132) |
| prior_selfcal | box_expansion | all | 90% / 4% / +1% / 92% (n=3425) | 80% / 5% / +2% / 92% (n=3499) | 53% / 8% / +1% / 87% (n=3132) |
| prior_selfcal | agreed | in path | 97% / 11% / +1% / 75% (n=87) | 80% / 16% / +13% / 59% (n=225) | 49% / 14% / +0% / 73% (n=495) |
| prior_selfcal noisy | agreed | all | 88% / 12% / +7% / 75% (n=3426) | 76% / 17% / +11% / 64% (n=3501) | 47% / 23% / +9% / 54% (n=3130) |
| prior_selfcal noisy | range_rate | all | 93% / 16% / -1% / 67% (n=3426) | 85% / 21% / +3% / 59% (n=3501) | 73% / 30% / -2% / 42% (n=3130) |
| prior_selfcal noisy | box_expansion | all | 89% / 10% / +0% / 85% (n=3426) | 79% / 13% / +1% / 76% (n=3501) | 51% / 18% / -4% / 64% (n=3130) |
| prior_selfcal noisy | agreed | in path | 97% / 13% / +5% / 76% (n=87) | 82% / 18% / +16% / 58% (n=225) | 48% / 20% / -5% / 58% (n=495) |

Objects NOT closing (ground truth slower than 0.5 m/s, or opening): share of object-frames with a TTC <= 4 s, i.e. a spurious caution if in path.

| Run | Object-frames | agreed | range rate | box expansion |
|---|---|---|---|---|
| oracle | 4599 | 0% | 1% | 0% |
| oracle noisy | 4599 | 0% | 1% | 0% |
| truefov_selfcal | 4599 | 0% | 0% | 0% |
| truefov_selfcal noisy | 4599 | 0% | 1% | 0% |
| prior_selfcal | 4599 | 0% | 0% | 0% |
| prior_selfcal noisy | 4599 | 0% | 0% | 0% |

Closing-speed error (median |v - v_GT|, m/s) by ground-truth range; share with a speed:

| Run | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|
| oracle | 0.71 (90%) | 0.96 (96%) | 1.52 (97%) | 3.67 (94%) |
| oracle noisy | 0.87 (92%) | 1.04 (96%) | 1.56 (97%) | 3.74 (94%) |
| truefov_selfcal | 0.81 (90%) | 0.73 (96%) | 1.09 (97%) | 2.09 (94%) |
| truefov_selfcal noisy | 0.90 (91%) | 0.88 (96%) | 1.27 (97%) | 2.46 (94%) |
| prior_selfcal | 1.03 (90%) | 0.91 (96%) | 1.16 (97%) | 2.17 (94%) |
| prior_selfcal noisy | 1.10 (91%) | 1.04 (96%) | 1.30 (97%) | 2.49 (94%) |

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
| truefov_selfcal | agreed | all | 91% / 5% / +4% / 85% (n=666) | 71% / 8% / +3% / 73% (n=1377) | 26% / 11% / -3% / 79% (n=2006) |
| truefov_selfcal | range_rate | all | 96% / 12% / +1% / 76% (n=666) | 86% / 22% / -6% / 56% (n=1377) | 75% / 26% / -18% / 48% (n=2006) |
| truefov_selfcal | box_expansion | all | 91% / 3% / +0% / 95% (n=666) | 72% / 3% / -1% / 98% (n=1377) | 30% / 7% / -5% / 95% (n=2006) |
| truefov_selfcal | agreed | in path | 79% / 8% / +8% / 78% (n=29) | 62% / 8% / +0% / 79% (n=226) | 21% / 6% / -4% / 89% (n=682) |
| truefov_selfcal noisy | agreed | all | 91% / 14% / +10% / 69% (n=665) | 67% / 19% / +6% / 64% (n=1376) | 29% / 21% / -10% / 60% (n=2004) |
| truefov_selfcal noisy | range_rate | all | 96% / 17% / -0% / 65% (n=665) | 81% / 24% / -4% / 51% (n=1376) | 71% / 32% / -22% / 37% (n=2004) |
| truefov_selfcal noisy | box_expansion | all | 92% / 11% / +3% / 81% (n=665) | 69% / 14% / -6% / 78% (n=1376) | 33% / 20% / -17% / 60% (n=2004) |
| truefov_selfcal noisy | agreed | in path | 83% / 13% / +13% / 62% (n=29) | 60% / 19% / -1% / 65% (n=226) | 22% / 23% / -13% / 53% (n=681) |
| prior_selfcal | agreed | all | 91% / 5% / +3% / 86% (n=666) | 70% / 7% / +2% / 75% (n=1377) | 26% / 11% / -3% / 79% (n=2006) |
| prior_selfcal | range_rate | all | 96% / 12% / +0% / 78% (n=666) | 86% / 21% / -7% / 58% (n=1377) | 73% / 26% / -18% / 49% (n=2006) |
| prior_selfcal | box_expansion | all | 91% / 3% / +0% / 95% (n=666) | 72% / 3% / -1% / 98% (n=1377) | 30% / 7% / -5% / 95% (n=2006) |
| prior_selfcal | agreed | in path | 79% / 9% / +9% / 78% (n=29) | 62% / 7% / +0% / 80% (n=226) | 21% / 6% / -5% / 89% (n=682) |
| prior_selfcal noisy | agreed | all | 91% / 14% / +9% / 69% (n=665) | 67% / 18% / +5% / 64% (n=1376) | 29% / 20% / -11% / 61% (n=2004) |
| prior_selfcal noisy | range_rate | all | 95% / 17% / -1% / 64% (n=665) | 81% / 25% / -4% / 51% (n=1376) | 69% / 31% / -24% / 37% (n=2004) |
| prior_selfcal noisy | box_expansion | all | 92% / 11% / +3% / 81% (n=665) | 69% / 14% / -6% / 78% (n=1376) | 33% / 20% / -17% / 60% (n=2004) |
| prior_selfcal noisy | agreed | in path | 83% / 14% / +14% / 62% (n=29) | 61% / 19% / -1% / 64% (n=226) | 22% / 23% / -13% / 53% (n=681) |

Objects NOT closing (ground truth slower than 0.5 m/s, or opening): share of object-frames with a TTC <= 4 s, i.e. a spurious caution if in path.

| Run | Object-frames | agreed | range rate | box expansion |
|---|---|---|---|---|
| oracle | 2079 | 0% | 0% | 0% |
| oracle noisy | 2078 | 1% | 2% | 1% |
| truefov_selfcal | 2079 | 0% | 1% | 0% |
| truefov_selfcal noisy | 2078 | 1% | 3% | 1% |
| prior_selfcal | 2079 | 0% | 1% | 0% |
| prior_selfcal noisy | 2078 | 1% | 3% | 1% |

Closing-speed error (median |v - v_GT|, m/s) by ground-truth range; share with a speed:

| Run | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|
| oracle | 0.29 (95%) | 0.53 (97%) | 1.58 (95%) | 3.99 (94%) |
| oracle noisy | 0.51 (95%) | 0.77 (97%) | 1.86 (94%) | 3.78 (94%) |
| truefov_selfcal | 0.34 (95%) | 0.64 (97%) | 1.44 (94%) | 4.49 (94%) |
| truefov_selfcal noisy | 0.54 (95%) | 0.93 (97%) | 1.81 (94%) | 3.90 (94%) |
| prior_selfcal | 0.34 (95%) | 0.67 (97%) | 1.43 (94%) | 4.49 (94%) |
| prior_selfcal noisy | 0.56 (95%) | 0.91 (97%) | 1.78 (94%) | 3.81 (94%) |

## Collision warning vs the same rule on ground truth

Ground-truth warning episode = consecutive frames with an in-path object (|x| < 1.8 m) at ground-truth TTC <= 2.5 s that does not only cross the lane (at its present sideways speed its centre is still within 3.2 m by then). In brackets: the same with crossing objects counted too. Hit = the pipeline shows 'warning' within the episode +- 0.5 s; delay = first pipeline warning - episode start. A pipeline warning episode is false if ground truth stays 'clear' over it +- 0.5 s ('at GT caution' if it reaches caution only).

Rule `agreed` is the shipped one; `range_rate_only` and `box_expansion_only` drive the same warning with one cue (ablation).

| Run | Rule | GT episodes | Hit | Median delay | Pipeline episodes | True | At GT caution | False | False / hour |
|---|---|---|---|---|---|---|---|---|---|
| oracle | agreed | 12 (26) | 11 (14) | +0.0 s | 16 | 11 | 2 | 3 | 13.5 |
| oracle noisy | agreed | 12 (26) | 11 (14) | -0.1 s | 23 | 10 | 4 | 9 | 40.6 |
| truefov_selfcal | agreed | 12 (26) | 11 (15) | -0.2 s | 22 | 11 | 2 | 9 | 40.6 |
| truefov_selfcal | range_rate_only | 12 (26) | 12 (16) | -0.3 s | 29 | 11 | 2 | 16 | 72.1 |
| truefov_selfcal | box_expansion_only | 12 (26) | 11 (15) | -0.5 s | 21 | 11 | 2 | 8 | 36.1 |
| truefov_selfcal noisy | agreed | 12 (26) | 11 (15) | -0.3 s | 29 | 10 | 3 | 16 | 72.1 |
| truefov_selfcal noisy | range_rate_only | 12 (26) | 11 (15) | -0.5 s | 41 | 10 | 2 | 29 | 130.7 |
| truefov_selfcal noisy | box_expansion_only | 12 (26) | 11 (15) | -0.5 s | 35 | 10 | 6 | 19 | 85.6 |
| prior_selfcal | agreed | 12 (26) | 11 (15) | -0.2 s | 21 | 11 | 2 | 8 | 36.1 |
| prior_selfcal noisy | agreed | 12 (26) | 11 (15) | -0.2 s | 32 | 10 | 3 | 19 | 85.6 |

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
| clear | 7129 | 196 | 409 |
| caution | 47 | 66 | 31 |
| warning | 4 | 6 | 99 |

**truefov_selfcal noisy**

| GT \ shown | clear | caution | warning |
|---|---|---|---|
| clear | 6826 | 369 | 539 |
| caution | 37 | 54 | 53 |
| warning | 4 | 4 | 101 |

**prior_selfcal**

| GT \ shown | clear | caution | warning |
|---|---|---|---|
| clear | 7216 | 148 | 370 |
| caution | 55 | 59 | 30 |
| warning | 4 | 8 | 97 |

**prior_selfcal noisy**

| GT \ shown | clear | caution | warning |
|---|---|---|---|
| clear | 6907 | 278 | 549 |
| caution | 36 | 58 | 50 |
| warning | 4 | 4 | 101 |

## Notes

- sequence 0017: level (too few labels for a road plane)
