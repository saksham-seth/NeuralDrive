# Calibrated range intervals (KITTI, leave one recording day out)

Ranges from ground-truth boxes with the true focal length and online self-calibration. Interval: Z * exp(+/- q * sqrt(1 + (Z / z0)^2)), split conformal on the other days (evaluation/conformal.py). Nominal coverage: 68%, 90%. Days with fewer than 100 objects are listed but not pooled.


## Vehicles

| Held-out day (fx) | Objects | z0 | Coverage at 68% (width) | Coverage at 90% (width) |
|---|---|---|---|---|
| 707.0 | 259 | 14 m | 65.6% (+/-13%) | 88.8% (+/-24%) |
| 721.5 | 11862 | 11 m | 44.0% (+/-7%) | 75.0% (+/-15%) |
| 718.3 | 511 | 14 m | 82.4% (+/-13%) | 94.5% (+/-24%) |
| 718.9 | 1102 | 14 m | 93.3% (+/-13%) | 97.2% (+/-24%) |

Pooled over held-out days, by estimated range (relative width is the full interval, hi - lo, over the estimate):

| Level | all | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|---|
| 68% | 49.8% (width 16%, n=13734) | 42.6% (width 7%, n=983) | 49.0% (width 10%, n=3630) | 52.6% (width 17%, n=6688) | 46.4% (width 28%, n=2433) |
| 90% | 77.7% (width 32%, n=13734) | 72.0% (width 15%, n=983) | 76.7% (width 21%, n=3630) | 80.0% (width 35%, n=6688) | 75.4% (width 57%, n=2433) |

Final fit (all days, n=13734): z0 = 13.6 m, q = 0.68: 0.0569, 0.9: 0.1025.

With the focal length guessed (90 deg HFOV), the same intervals cover: 68% -> 34.3%, 90% -> 62.2%.


## Pedestrians

| Held-out day (fx) | Objects | z0 | Coverage at 68% (width) | Coverage at 90% (width) |
|---|---|---|---|---|
| 707.0 | 1173 | 23 m | 55.7% (+/-10%) | 71.4% (+/-16%) |
| 721.5 | 950 | 6 m | 86.3% (+/-18%) | 98.2% (+/-34%) |
| 718.3 | 687 | 9 m | 76.4% (+/-12%) | 95.6% (+/-23%) |

Pooled over held-out days, by estimated range (relative width is the full interval, hi - lo, over the estimate):

| Level | all | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|---|
| 68% | 71.1% (width 24%, n=2810) | 77.9% (width 19%, n=745) | 69.2% (width 23%, n=1031) | 68.3% (width 35%, n=858) | 67.6% (width 73%, n=176) |
| 90% | 86.4% (width 43%, n=2810) | 91.9% (width 31%, n=745) | 88.8% (width 42%, n=1031) | 80.7% (width 68%, n=858) | 76.7% (width 142%, n=176) |

Final fit (all days, n=2810): z0 = 12.4 m, q = 0.68: 0.0725, 0.9: 0.1354.

With the focal length guessed (90 deg HFOV), the same intervals cover: 68% -> 42.8%, 90% -> 80.5%.

