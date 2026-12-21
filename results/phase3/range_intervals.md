# Calibrated range intervals (KITTI: held-out drives and held-out days)

Ranges from ground-truth boxes with the true focal length and online self-calibration per drive. Interval: Z * exp(+/- q * sqrt(1 + (Z / z0)^2)), z0 and q by split conformal on the training part of each split (evaluation/conformal.py). Nominal coverage: 68%, 90%. Held-out drives: a new video from a camera seen in calibration. Held-out days: a new camera. A drive is 'short' when its own coverage is more than 10 points below nominal (drives with at least 20 objects). Days with fewer than 100 objects are listed but not pooled.


## Vehicles

Held-out drives (10-fold over drives), by estimated range:

| Level | all | 0-10 m | 10-20 m | 20-40 m | 40+ m | Drives short by > 10 points |
|---|---|---|---|---|---|---|
| 68% | 68.3% (width 24%, n=13744) | 65.6% (width 14%, n=975) | 67.6% (width 17%, n=3702) | 70.8% (width 26%, n=6614) | 63.7% (width 41%, n=2453) | 36% of 47 (median drive 67%) |
| 90% | 90.0% (width 44%, n=13744) | 89.9% (width 27%, n=975) | 90.1% (width 33%, n=3702) | 90.1% (width 48%, n=6614) | 89.8% (width 76%, n=2453) | 23% of 47 (median drive 92%) |

Held-out recording days (a new camera):

| Held-out day (fx) | Objects | z0 | Coverage at 68% (width) | Coverage at 90% (width) |
|---|---|---|---|---|
| 721.5 | 11871 | 17 m | 56.2% (+/-9%) | 86.4% (+/-19%) |
| 707.0 | 260 | 17 m | 52.7% (+/-12%) | 73.5% (+/-22%) |
| 718.3 | 511 | 16 m | 74.8% (+/-12%) | 87.9% (+/-23%) |
| 718.9 | 1102 | 17 m | 86.8% (+/-13%) | 97.4% (+/-24%) |

Pooled over held-out days, by estimated range (relative width is the full interval, hi - lo, over the estimate):

| Level | all | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|---|
| 68% | 59.3% (width 19%, n=13744) | 57.2% (width 11%, n=975) | 58.6% (width 14%, n=3702) | 62.6% (width 21%, n=6614) | 52.1% (width 33%, n=2453) |
| 90% | 87.1% (width 40%, n=13744) | 87.4% (width 24%, n=975) | 86.7% (width 29%, n=3702) | 87.5% (width 43%, n=6614) | 86.3% (width 68%, n=2453) |

Final fit (all days, n=13744): z0 = 16.6 m, q = 0.68: 0.0634, 0.9: 0.1184.

With the focal length guessed (90 deg HFOV), the same intervals cover: 68% -> 34.9%, 90% -> 63.6%.


## Pedestrians

Held-out drives (10-fold over drives), by estimated range:

| Level | all | 0-10 m | 10-20 m | 20-40 m | 40+ m | Drives short by > 10 points |
|---|---|---|---|---|---|---|
| 68% | 65.5% (width 27%, n=2810) | 66.4% (width 16%, n=819) | 61.1% (width 26%, n=1010) | 72.9% (width 49%, n=741) | 58.3% (width 94%, n=240) | 35% of 23 (median drive 83%) |
| 90% | 84.6% (width 48%, n=2810) | 86.2% (width 29%, n=819) | 83.4% (width 46%, n=1010) | 86.0% (width 90%, n=741) | 80.4% (width 192%, n=240) | 17% of 23 (median drive 99%) |

Held-out recording days (a new camera):

| Held-out day (fx) | Objects | z0 | Coverage at 68% (width) | Coverage at 90% (width) |
|---|---|---|---|---|
| 721.5 | 950 | 5 m | 93.9% (+/-25%) | 99.1% (+/-43%) |
| 707.0 | 1173 | 30 m | 57.5% (+/-12%) | 72.2% (+/-21%) |
| 718.3 | 687 | 3 m | 63.2% (+/-13%) | 85.2% (+/-24%) |

Pooled over held-out days, by estimated range (relative width is the full interval, hi - lo, over the estimate):

| Level | all | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|---|
| 68% | 71.2% (width 29%, n=2810) | 77.4% (width 24%, n=819) | 68.5% (width 28%, n=1010) | 74.8% (width 50%, n=741) | 50.4% (width 95%, n=240) |
| 90% | 84.4% (width 50%, n=2810) | 90.6% (width 39%, n=819) | 88.4% (width 49%, n=1010) | 81.5% (width 87%, n=741) | 55.8% (width 168%, n=240) |

Final fit (all days, n=2810): z0 = 5.7 m, q = 0.68: 0.0508, 0.9: 0.0965.

With the focal length guessed (90 deg HFOV), the same intervals cover: 68% -> 35.6%, 90% -> 62.8%.

