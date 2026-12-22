# Cityscapes 3D range evaluation (val, 500 images)

Vehicles, KITTI-moderate equivalent. Prior: HFOV 90 deg, height 1.35 m. Modes ending in _raw and calibrated_full use no contact offset; the rest subtract models/geometry.CONTACT_OFFSET_M (fitted on train).

| City | Images | True HFOV | Horizon row / height (extrinsics) | detected_prior | detected_truefov | prior_selfcal | truefov_selfcal |
|---|---|---|---|---|---|---|---|
| frankfurt | 267 | 48.6 deg | 102.0 / 1.18 m | 99.2 / 1.31 m | 99.2 / 1.31 m | 100.6 / 1.23 m | 100.6 / 1.23 m |
| lindau | 59 | 48.7 deg | 106.8 / 1.22 m | 109.8 / 1.12 m | 109.8 / 1.12 m | 110.9 / 1.05 m | 110.9 / 1.05 m |
| munster | 174 | 48.7 deg | 106.8 / 1.22 m | 108.5 / 1.31 m | 108.5 / 1.31 m | 107.7 / 1.31 m | 107.7 / 1.31 m |

| Mode | Range bin | N | Median abs. error | Median AbsRel | Median bias | No range |
|---|---|---|---|---|---|---|
| calibrated_full | all | 1470 | 2.85 m | 11.5% | -4.6% | 0.5% |
| calibrated_full | 0-10 m | 104 | 0.36 m | 5.4% | -2.3% | 0.0% |
| calibrated_full | 10-20 m | 324 | 1.10 m | 7.5% | -3.5% | 0.0% |
| calibrated_full | 20-40 m | 678 | 3.53 m | 12.3% | -5.1% | 0.1% |
| calibrated_full | 40+ m | 364 | 10.78 m | 22.0% | -8.8% | 1.9% |
| calibrated_raw | all | 1470 | 2.85 m | 11.6% | +0.4% | 1.1% |
| calibrated_raw | 0-10 m | 104 | 0.63 m | 7.1% | +7.1% | 0.0% |
| calibrated_raw | 10-20 m | 324 | 1.05 m | 6.8% | +2.4% | 0.0% |
| calibrated_raw | 20-40 m | 678 | 3.40 m | 12.2% | -1.7% | 0.3% |
| calibrated_raw | 40+ m | 364 | 10.86 m | 21.4% | -4.9% | 3.8% |
| calibrated | all | 1470 | 2.92 m | 11.7% | -3.5% | 1.1% |
| calibrated | 0-10 m | 104 | 0.43 m | 5.5% | -0.9% | 0.0% |
| calibrated | 10-20 m | 324 | 1.11 m | 7.4% | -2.1% | 0.0% |
| calibrated | 20-40 m | 678 | 3.76 m | 12.7% | -4.2% | 0.3% |
| calibrated | 40+ m | 364 | 11.17 m | 22.3% | -6.9% | 3.8% |
| truefov_selfcal | all | 1470 | 2.92 m | 11.6% | +1.0% | 1.0% |
| truefov_selfcal | 0-10 m | 104 | 0.52 m | 6.6% | +3.8% | 0.0% |
| truefov_selfcal | 10-20 m | 324 | 1.21 m | 7.7% | +1.3% | 0.0% |
| truefov_selfcal | 20-40 m | 678 | 3.48 m | 12.4% | +0.8% | 0.4% |
| truefov_selfcal | 40+ m | 364 | 10.01 m | 20.2% | -1.2% | 3.3% |
| prior_selfcal | all | 1470 | 14.21 m | 56.2% | -56.1% | 1.0% |
| prior_selfcal | 0-10 m | 104 | 4.65 m | 57.6% | -57.6% | 0.0% |
| prior_selfcal | 10-20 m | 324 | 8.49 m | 56.3% | -56.3% | 0.0% |
| prior_selfcal | 20-40 m | 678 | 15.56 m | 55.6% | -55.4% | 0.4% |
| prior_selfcal | 40+ m | 364 | 26.58 m | 56.5% | -55.7% | 3.3% |
| detected_truefov_raw | all | 1398 | 2.90 m | 13.0% | +7.0% | 0.6% |
| detected_truefov_raw | 0-10 m | 103 | 1.15 m | 14.6% | +14.6% | 0.0% |
| detected_truefov_raw | 10-20 m | 320 | 1.45 m | 10.5% | +8.6% | 0.0% |
| detected_truefov_raw | 20-40 m | 664 | 3.54 m | 12.7% | +5.7% | 0.6% |
| detected_truefov_raw | 40+ m | 311 | 8.51 m | 18.2% | +2.7% | 1.6% |
| detected_truefov | all | 1398 | 2.76 m | 11.5% | +3.1% | 0.6% |
| detected_truefov | 0-10 m | 103 | 0.60 m | 7.6% | +6.0% | 0.0% |
| detected_truefov | 10-20 m | 320 | 1.12 m | 7.3% | +3.4% | 0.0% |
| detected_truefov | 20-40 m | 664 | 3.47 m | 12.4% | +2.9% | 0.6% |
| detected_truefov | 40+ m | 311 | 8.42 m | 17.5% | +1.0% | 1.6% |
| detected_prior | all | 1398 | 13.72 m | 55.4% | -55.2% | 0.6% |
| detected_prior | 0-10 m | 103 | 4.56 m | 56.5% | -56.5% | 0.0% |
| detected_prior | 10-20 m | 320 | 8.35 m | 55.5% | -55.5% | 0.0% |
| detected_prior | 20-40 m | 664 | 15.21 m | 54.6% | -54.5% | 0.6% |
| detected_prior | 40+ m | 311 | 26.12 m | 55.7% | -54.9% | 1.6% |

D-FINE recall of eligible vehicles (IoU >= 0.5, threshold 0.5), by true range: 0-10 m 99% (n=104), 10-20 m 99% (n=324), 20-40 m 98% (n=678), 40+ m 85% (n=364), all 95% (n=1470)


The shipped intervals (models/range_intervals.json: KITTI + Cityscapes train) applied here:

| Mode | Level | all | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|---|---|
| calibrated | 68% | 66.2% (n=1454) | 78.9% (n=114) | 64.2% (n=371) | 63.3% (n=668) | 70.1% (n=301) |
| calibrated | 90% | 86.5% (n=1454) | 94.7% (n=114) | 81.7% (n=371) | 85.0% (n=668) | 92.4% (n=301) |
| truefov_selfcal | 68% | 68.5% (n=1455) | 72.8% (n=103) | 67.5% (n=348) | 69.1% (n=651) | 67.1% (n=353) |
| truefov_selfcal | 90% | 89.6% (n=1455) | 94.2% (n=103) | 86.8% (n=348) | 89.2% (n=651) | 91.5% (n=353) |
| detected_truefov_raw | 68% | 64.9% (n=1389) | 39.0% (n=77) | 58.9% (n=319) | 70.2% (n=644) | 66.2% (n=349) |
| detected_truefov_raw | 90% | 90.1% (n=1389) | 72.7% (n=77) | 89.3% (n=319) | 91.1% (n=644) | 92.8% (n=349) |
| detected_truefov | 68% | 69.3% (n=1389) | 75.0% (n=96) | 67.1% (n=331) | 70.8% (n=631) | 66.8% (n=331) |
| detected_truefov | 90% | 90.9% (n=1389) | 92.7% (n=96) | 89.7% (n=331) | 90.8% (n=631) | 91.5% (n=331) |
