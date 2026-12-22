# Calibrated range intervals (KITTI held-out drives and days; Cityscapes 3D held-out cities)

Ranges from ground-truth boxes with the true focal length and online self-calibration per drive. Interval: Z * exp(+/- q * sqrt(1 + (Z / z0)^2)), z0 and q by split conformal on the training part of each split (evaluation/conformal.py). Nominal coverage: 68%, 90%. Held-out drives: a new video from a camera seen in calibration. Held-out days: a new camera. A drive is 'short' when its own coverage is more than 10 points below nominal (drives with at least 20 objects). Days with fewer than 100 objects are listed but not pooled.


## Vehicles

Held-out drives (10-fold over drives), by estimated range:

| Level | all | 0-10 m | 10-20 m | 20-40 m | 40+ m | Drives short by > 10 points |
|---|---|---|---|---|---|---|
| 68% | 68.3% (width 21%, n=13744) | 64.6% (width 14%, n=992) | 68.7% (width 16%, n=3726) | 70.1% (width 23%, n=6761) | 63.8% (width 34%, n=2265) | 32% of 47 (median drive 69%) |
| 90% | 90.1% (width 40%, n=13744) | 89.5% (width 27%, n=992) | 90.2% (width 31%, n=3726) | 90.3% (width 44%, n=6761) | 89.5% (width 66%, n=2265) | 26% of 47 (median drive 91%) |

Held-out recording days (a new camera):

| Held-out day (fx) | Objects | z0 | Coverage at 68% (width) | Coverage at 90% (width) |
|---|---|---|---|---|
| 721.5 | 11871 | 17 m | 61.4% (+/-9%) | 89.0% (+/-20%) |
| 707.0 | 260 | 20 m | 58.5% (+/-10%) | 70.4% (+/-20%) |
| 718.3 | 511 | 19 m | 71.6% (+/-11%) | 86.7% (+/-21%) |
| 718.9 | 1102 | 20 m | 78.9% (+/-11%) | 97.1% (+/-22%) |

Pooled over held-out days, by estimated range (relative width is the full interval, hi - lo, over the estimate):

| Level | all | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|---|
| 68% | 63.1% (width 19%, n=13744) | 57.7% (width 11%, n=992) | 61.6% (width 14%, n=3726) | 65.8% (width 20%, n=6761) | 59.8% (width 31%, n=2265) |
| 90% | 89.2% (width 40%, n=13744) | 85.3% (width 24%, n=992) | 88.5% (width 30%, n=3726) | 90.0% (width 43%, n=6761) | 89.6% (width 66%, n=2265) |

KITTI fit (all days, n=13744; not shipped: the vehicle model is the two-camera fit below): z0 = 19.2 m, q = 0.68: 0.0622, 0.9: 0.1205.

With the focal length guessed (90 deg HFOV), the same intervals cover: 68% -> 30.0%, 90% -> 61.0%.


## Pedestrians

Held-out drives (10-fold over drives), by estimated range:

| Level | all | 0-10 m | 10-20 m | 20-40 m | 40+ m | Drives short by > 10 points |
|---|---|---|---|---|---|---|
| 68% | 65.8% (width 27%, n=2810) | 66.5% (width 17%, n=840) | 61.4% (width 26%, n=1022) | 74.3% (width 50%, n=716) | 56.9% (width 98%, n=232) | 35% of 23 (median drive 73%) |
| 90% | 85.3% (width 49%, n=2810) | 87.3% (width 31%, n=840) | 84.1% (width 48%, n=1022) | 86.3% (width 92%, n=716) | 80.2% (width 196%, n=232) | 22% of 23 (median drive 100%) |

Held-out recording days (a new camera):

| Held-out day (fx) | Objects | z0 | Coverage at 68% (width) | Coverage at 90% (width) |
|---|---|---|---|---|
| 721.5 | 950 | 5 m | 89.7% (+/-24%) | 96.8% (+/-40%) |
| 707.0 | 1173 | 31 m | 56.2% (+/-12%) | 74.5% (+/-22%) |
| 718.3 | 687 | 3 m | 62.4% (+/-13%) | 85.9% (+/-25%) |

Pooled over held-out days, by estimated range (relative width is the full interval, hi - lo, over the estimate):

| Level | all | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|---|
| 68% | 69.0% (width 28%, n=2810) | 76.3% (width 23%, n=840) | 66.3% (width 29%, n=1022) | 70.9% (width 49%, n=716) | 48.7% (width 93%, n=232) |
| 90% | 84.8% (width 52%, n=2810) | 91.1% (width 43%, n=840) | 88.9% (width 50%, n=1022) | 81.4% (width 86%, n=716) | 54.7% (width 166%, n=232) |

KITTI fit (all days, n=2810; the shipped model): z0 = 5.9 m, q = 0.68: 0.0539, 0.9: 0.1019.

With the focal length guessed (90 deg HFOV), the same intervals cover: 68% -> 34.3%, 90% -> 61.0%.


## Vehicles on two cameras (KITTI + Cityscapes 3D)

KITTI: 13744 vehicles, ground-truth boxes. Cityscapes 3D: the pipeline's D-FINE boxes matched at IoU 0.5, true focal length, self-calibration per city, contact offset; train 8035 vehicles (18 cities), val 1390 (frankfurt, lindau, munster, in no calibration set). The shipped model: KITTI + Cityscapes train, the larger of the two cameras' quantiles (conformal.calibrate_worst_group). 'A -> B': calibrated on A, coverage on B, by estimated range.

| Calibrated on -> tested on | Level | all | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|---|---|
| kitti -> cityscapes val | 68% | 49.1% (width 22%, n=1390) | 52.6% (width 14%, n=97) | 52.4% (width 16%, n=328) | 50.9% (width 22%, n=629) | 41.4% (width 36%, n=336) |
| kitti -> cityscapes val | 90% | 79.8% (width 43%, n=1390) | 81.4% (width 26%, n=97) | 79.6% (width 31%, n=328) | 80.8% (width 44%, n=629) | 77.7% (width 70%, n=336) |
| cityscapes train -> kitti | 68% | 84.8% (width 33%, n=13744) | 84.2% (width 23%, n=992) | 86.5% (width 26%, n=3726) | 85.0% (width 35%, n=6761) | 81.6% (width 51%, n=2265) |
| cityscapes train -> kitti | 90% | 96.5% (width 60%, n=13744) | 96.7% (width 42%, n=992) | 96.2% (width 47%, n=3726) | 96.5% (width 64%, n=6761) | 96.9% (width 95%, n=2265) |
| cityscapes train -> cityscapes val | 68% | 70.9% (width 35%, n=1390) | 78.4% (width 23%, n=97) | 72.0% (width 27%, n=328) | 73.0% (width 35%, n=629) | 63.7% (width 55%, n=336) |
| cityscapes train -> cityscapes val | 90% | 91.0% (width 63%, n=1390) | 95.9% (width 42%, n=97) | 89.6% (width 48%, n=328) | 91.1% (width 64%, n=629) | 90.8% (width 102%, n=336) |
| both -> cityscapes val | 68% | 71.1% (width 35%, n=1390) | 75.3% (width 21%, n=97) | 70.4% (width 26%, n=328) | 73.8% (width 36%, n=629) | 65.5% (width 57%, n=336) |
| both -> cityscapes val | 90% | 91.2% (width 63%, n=1390) | 95.9% (width 39%, n=97) | 89.6% (width 46%, n=328) | 91.1% (width 64%, n=629) | 91.4% (width 105%, n=336) |
| both, kitti drives held out (10-fold) | 68% | 84.7% (width 33%, n=13744) | 80.8% (width 21%, n=992) | 85.3% (width 25%, n=3726) | 85.3% (width 36%, n=6761) | 83.8% (width 54%, n=2265) |
| both, kitti drives held out (10-fold) | 90% | 96.5% (width 59%, n=13744) | 96.4% (width 39%, n=992) | 95.8% (width 46%, n=3726) | 96.5% (width 64%, n=6761) | 97.5% (width 98%, n=2265) |

Shipped model on each held-out Cityscapes city: frankfurt: 68% -> 72.8%, 90% -> 90.6%; lindau: 68% -> 56.6%, 90% -> 79.2%; munster: 68% -> 71.6%, 90% -> 94.1%.

Shipped vehicle fit: z0 = 19.2 m, q = 0.68: 0.0986, 0.9: 0.1762; per camera: kitti 0.68: 0.0622, 0.9: 0.1205; cityscapes_train 0.68: 0.0986, 0.9: 0.1762.

