# The collision warning end to end on KITTI tracking

Generated 2026-12-22 15:50 UTC by `scripts/evaluate_kitti_fcw.py`. 21 training sequences, 8008 images at 10 Hz (13.3 min). Boxes from D-FINE, occluders from SegFormer, horizon and camera height estimated online; the labels are used only for scoring. Events, hits and false warnings are defined as in `ttc_kitti_tracking.md`.

## Warning

| Boxes | Field of view | Events | Hit | Median delay | Warnings shown | True | At true caution | False | False / hour |
|---|---|---|---|---|---|---|---|---|---|
| detector | given | 26 | 23 (88%) | +0.1 s | 32 | 18 | 1 | 13 | 58.4 |
| detector | unknown | 26 | 23 (88%) | +0.1 s | 35 | 18 | 3 | 14 | 62.9 |
| labelled | given | 26 | 23 (88%) | -0.1 s | 24 | 15 | 3 | 6 | 27.0 |
| labelled + noise | given | 26 | 23 (88%) | -0.5 s | 36 | 17 | 7 | 12 | 54.1 |
| labelled | unknown | 26 | 23 (88%) | -0.1 s | 23 | 15 | 3 | 5 | 22.5 |
| labelled + noise | unknown | 26 | 23 (88%) | -0.5 s | 38 | 17 | 6 | 15 | 67.6 |

### Field of view given

Level shown per frame (rows: ground truth):

| | clear | caution | warning |
|---|---|---|---|
| clear | 6699 | 383 | 387 |
| caution | 153 | 130 | 55 |
| warning | 8 | 30 | 163 |

False warnings (13):

| Drive | Frames | Shown | What was there |
|---|---|---|---|
| 0000 | 39-57 | bicycle at 6 m, TTC 1.9 s | no labelled object under the box |
| 0001 | 62-71 | car at 27 m, TTC 2.5 s | Car, 29 m ahead, 2.4 m right of centre, true TTC 2.5 s |
| 0004 | 96-106 | person at 53 m, TTC 2.1 s | no labelled object under the box |
| 0004 | 188-207 | person at 21 m, TTC 2.3 s | Cyclist, 27 m ahead, 2.3 m right of centre, true TTC 1.9 s |
| 0007 | 2-14 | car at 8 m, TTC 1.0 s | Car, 9 m ahead, 2.1 m left of centre, true TTC 1.0 s |
| 0007 | 100-117 | car at 34 m, TTC 2.4 s | no labelled object under the box |
| 0007 | 120-132 | car at 15 m, TTC 1.6 s | Car, 20 m ahead, 2.9 m right of centre, mostly hidden, true TTC 2.2 s |
| 0007 | 387-403 | car at 19 m, TTC 2.4 s | Car, 19 m ahead, 2.1 m right of centre, true TTC 2.2 s |
| 0008 | 156-185 | person at 22 m, TTC 2.5 s | no labelled object under the box |
| 0019 | 304-320 | person at 13 m, TTC 2.1 s | no labelled object under the box |
| 0019 | 369-379 | person at 8 m, TTC 2.5 s | Pedestrian, 5 m ahead, 1.2 m left of centre, true TTC 6.9 s |
| 0019 | 491-503 | bicycle at 10 m, TTC 1.6 s | no labelled object under the box |
| 0019 | 804-814 | bicycle at 13 m, TTC 2.3 s | no labelled object under the box |

Missed events (3):

| Drive | Frames | Object | Lowest true TTC |
|---|---|---|---|
| 0007 | 53-53 | Car, 14 m ahead, 1.5 m right of centre | 2.4 s |
| 0013 | 283-283 | Pedestrian, 17 m ahead, 1.7 m right of centre | 2.5 s |
| 0017 | 140-143 | Pedestrian, 3 m ahead, 1.7 m right of centre | 1.9 s |

### Field of view unknown

Level shown per frame (rows: ground truth):

| | clear | caution | warning |
|---|---|---|---|
| clear | 6683 | 369 | 417 |
| caution | 153 | 128 | 57 |
| warning | 8 | 27 | 166 |

False warnings (14):

| Drive | Frames | Shown | What was there |
|---|---|---|---|
| 0000 | 39-57 | bicycle at 5 m, TTC 1.9 s | no labelled object under the box |
| 0001 | 62-71 | car at 23 m, TTC 2.5 s | Car, 29 m ahead, 2.4 m right of centre, true TTC 2.5 s |
| 0004 | 96-106 | person at 44 m, TTC 2.1 s | no labelled object under the box |
| 0004 | 188-207 | person at 18 m, TTC 2.3 s | Cyclist, 27 m ahead, 2.3 m right of centre, true TTC 1.9 s |
| 0007 | 2-14 | car at 7 m, TTC 1.0 s | Car, 9 m ahead, 2.1 m left of centre, true TTC 1.0 s |
| 0007 | 100-117 | car at 29 m, TTC 2.3 s | no labelled object under the box |
| 0007 | 120-133 | car at 13 m, TTC 1.6 s | Car, 20 m ahead, 2.9 m right of centre, mostly hidden, true TTC 2.2 s |
| 0007 | 387-403 | car at 16 m, TTC 2.4 s | Car, 19 m ahead, 2.1 m right of centre, true TTC 2.2 s |
| 0008 | 156-185 | person at 19 m, TTC 2.5 s | no labelled object under the box |
| 0008 | 350-360 | car at 53 m, TTC 2.0 s | Car, 58 m ahead, 17.7 m left of centre, mostly hidden, true TTC 1.8 s |
| 0019 | 304-320 | person at 12 m, TTC 2.1 s | no labelled object under the box |
| 0019 | 369-379 | person at 6 m, TTC 2.5 s | Pedestrian, 5 m ahead, 1.2 m left of centre, true TTC 6.9 s |
| 0019 | 491-503 | bicycle at 8 m, TTC 1.6 s | no labelled object under the box |
| 0019 | 803-814 | bicycle at 11 m, TTC 2.5 s | no labelled object under the box |

Missed events (3):

| Drive | Frames | Object | Lowest true TTC |
|---|---|---|---|
| 0007 | 53-53 | Car, 14 m ahead, 1.5 m right of centre | 2.4 s |
| 0013 | 283-283 | Pedestrian, 17 m ahead, 1.7 m right of centre | 2.5 s |
| 0017 | 140-143 | Pedestrian, 3 m ahead, 1.7 m right of centre | 1.9 s |

## Time to collision

Closing objects, by true TTC. Available = share of labelled object-frames with an estimate (a missed detection counts as none); matched at IoU 0.5. Error = median |TTC - true| / true, bias = median signed.

| Field of view | Objects | 0-2 s: avail / error / bias | 2-4 s | 4-8 s |
|---|---|---|---|---|
| given | vehicles | 93% / 10% / +9% (n=3488) | 83% / 16% / +12% (n=3580) | 57% / 19% / +11% (n=3180) |
| given | vehicles, in the lane | 100% / 15% / +13% (n=88) | 86% / 24% / +23% (n=228) | 54% / 14% / +8% (n=499) |
| given | people, cyclists | 66% / 21% / +20% (n=671) | 60% / 19% / +16% (n=1388) | 27% / 24% / +3% (n=2030) |
| given | people, cyclists, in the lane | 72% / 19% / +19% (n=29) | 60% / 27% / +27% (n=227) | 18% / 18% / +11% (n=685) |
| unknown | vehicles | 93% / 9% / +8% (n=3488) | 83% / 15% / +11% (n=3580) | 59% / 19% / +11% (n=3180) |
| unknown | vehicles, in the lane | 100% / 17% / +13% (n=88) | 85% / 21% / +20% (n=228) | 57% / 14% / +9% (n=499) |
| unknown | people, cyclists | 66% / 21% / +20% (n=671) | 59% / 18% / +15% (n=1388) | 27% / 23% / +2% (n=2030) |
| unknown | people, cyclists, in the lane | 72% / 18% / +18% (n=29) | 59% / 23% / +23% (n=227) | 18% / 19% / +10% (n=685) |

## Distance to vehicles

Median error by true distance, on the tracked (filtered) range; share of labelled vehicles with one.

| Field of view | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|
| given | 8%, bias +1% (100% of 1446) | 6%, bias +1% (99% of 3982) | 6%, bias +0% (95% of 7769) | 8%, bias +2% (95% of 5127) |
| unknown | 15%, bias -15% (100% of 1446) | 14%, bias -14% (99% of 3982) | 14%, bias -14% (95% of 7769) | 14%, bias -12% (95% of 5127) |
