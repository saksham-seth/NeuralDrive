# The collision warning end to end on KITTI tracking

Generated 2026-12-22 17:29 UTC by `scripts/evaluate_kitti_fcw.py`. 21 training sequences, 8008 images at 10 Hz (13.3 min). Boxes from D-FINE, occluders from SegFormer, horizon and camera height estimated online; the labels are used only for scoring. Events, hits and false warnings are defined as in `ttc_kitti_tracking.md`. In brackets: events and hits if objects that only cross the lane count as events too.

## Warning

| Boxes | Field of view | Events | Hit | Median delay | Warnings shown | True | At true caution | False | False / hour |
|---|---|---|---|---|---|---|---|---|---|
| detector | given | 12 (26) | 11 (14) | +0.1 s | 27 | 10 | 3 | 14 | 62.9 |
| detector | unknown | 12 (26) | 11 (14) | +0.1 s | 28 | 10 | 3 | 15 | 67.4 |
| labelled | given | 12 (26) | 11 (15) | -0.1 s | 22 | 11 | 2 | 9 | 40.6 |
| labelled + noise | given | 12 (26) | 11 (15) | -0.1 s | 32 | 10 | 4 | 18 | 81.1 |
| labelled | unknown | 12 (26) | 11 (15) | -0.1 s | 21 | 11 | 2 | 8 | 36.1 |
| labelled + noise | unknown | 12 (26) | 11 (15) | -0.1 s | 34 | 10 | 4 | 20 | 90.1 |

### Field of view given

Level shown per frame (rows: ground truth):

| | clear | caution | warning |
|---|---|---|---|
| clear | 7016 | 353 | 386 |
| caution | 64 | 58 | 22 |
| warning | 7 | 12 | 90 |

False warnings (14):

| Drive | Frames | Shown | What was there |
|---|---|---|---|
| 0000 | 39-57 | bicycle at 6 m, TTC 1.9 s | no labelled object under the box |
| 0000 | 151-153 | car at 16 m, TTC 1.8 s | Car, 17 m ahead, 1.5 m right of centre, mostly hidden, true TTC 2.5 s |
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

Missed events (1):

| Drive | Frames | Object | Lowest true TTC |
|---|---|---|---|
| 0017 | 140-143 | Pedestrian, 3 m ahead, 1.7 m right of centre | 1.9 s |

No warning because the object only crosses the lane (11):

| Drive | Frames | Object | Lowest true TTC | Where the labels have it then |
|---|---|---|---|---|
| 0001 | 220-225 | Van, 6 m ahead, 1.5 m right of centre | 1.1 s | 3.6 m right, 0.8 s later |
| 0001 | 227-232 | Car, 10 m ahead, 1.6 m right of centre | 1.4 s | 3.5 m right, 1.0 s later |
| 0004 | 14-16 | Van, 14 m ahead, 1.1 m left of centre | 1.5 s | 8.3 m left, 0.7 s later |
| 0004 | 23-25 | Car, 12 m ahead, 1.5 m left of centre | 1.0 s | 6.4 m left, 0.5 s later |
| 0004 | 29-30 | Car, 16 m ahead, 0.9 m left of centre | 1.3 s | 7.2 m left, 0.7 s later |
| 0004 | 33-34 | Car, 24 m ahead, 1.8 m left of centre | 2.0 s | 8.4 m left, 1.2 s later |
| 0007 | 53-53 | Car, 14 m ahead, 1.5 m right of centre | 2.4 s | 3.2 m right, 1.9 s later |
| 0009 | 133-137 | Car, 11 m ahead, 1.5 m left of centre | 1.7 s | 5.3 m left, 1.2 s later |
| 0009 | 145-149 | Car, 11 m ahead, 1.5 m left of centre | 1.6 s | 3.7 m left, 1.5 s later |
| 0010 | 269-272 | Car, 49 m ahead, 1.6 m left of centre | 1.5 s | 4.1 m left, 1.5 s later |
| 0013 | 283-283 | Pedestrian, 17 m ahead, 1.7 m right of centre | 2.5 s | 2.5 m right, 2.1 s later |

### Field of view unknown

Level shown per frame (rows: ground truth):

| | clear | caution | warning |
|---|---|---|---|
| clear | 7009 | 344 | 402 |
| caution | 64 | 58 | 22 |
| warning | 7 | 9 | 93 |

False warnings (15):

| Drive | Frames | Shown | What was there |
|---|---|---|---|
| 0000 | 39-57 | bicycle at 5 m, TTC 1.9 s | no labelled object under the box |
| 0000 | 151-153 | car at 10 m, TTC 1.8 s | Car, 12 m ahead, 2.1 m right of centre, mostly hidden, true TTC 1.7 s |
| 0001 | 62-71 | car at 23 m, TTC 2.5 s | Car, 29 m ahead, 2.4 m right of centre, true TTC 2.5 s |
| 0002 | 113-126 | car at 37 m, TTC 1.3 s | no labelled object under the box |
| 0004 | 96-106 | person at 44 m, TTC 2.1 s | no labelled object under the box |
| 0004 | 188-207 | person at 18 m, TTC 2.3 s | Cyclist, 27 m ahead, 2.3 m right of centre, true TTC 1.9 s |
| 0007 | 2-14 | car at 7 m, TTC 1.0 s | Car, 9 m ahead, 2.1 m left of centre, true TTC 1.0 s |
| 0007 | 100-117 | car at 29 m, TTC 2.3 s | no labelled object under the box |
| 0007 | 120-133 | car at 13 m, TTC 1.6 s | Car, 20 m ahead, 2.9 m right of centre, mostly hidden, true TTC 2.2 s |
| 0007 | 387-403 | car at 16 m, TTC 2.4 s | Car, 19 m ahead, 2.1 m right of centre, true TTC 2.2 s |
| 0008 | 156-185 | person at 19 m, TTC 2.5 s | no labelled object under the box |
| 0019 | 304-320 | person at 12 m, TTC 2.1 s | no labelled object under the box |
| 0019 | 369-379 | person at 6 m, TTC 2.5 s | Pedestrian, 5 m ahead, 1.2 m left of centre, true TTC 6.9 s |
| 0019 | 491-503 | bicycle at 8 m, TTC 1.6 s | no labelled object under the box |
| 0019 | 803-814 | bicycle at 11 m, TTC 2.5 s | no labelled object under the box |

Missed events (1):

| Drive | Frames | Object | Lowest true TTC |
|---|---|---|---|
| 0017 | 140-143 | Pedestrian, 3 m ahead, 1.7 m right of centre | 1.9 s |

No warning because the object only crosses the lane (11):

| Drive | Frames | Object | Lowest true TTC | Where the labels have it then |
|---|---|---|---|---|
| 0001 | 220-225 | Van, 6 m ahead, 1.5 m right of centre | 1.1 s | 3.6 m right, 0.8 s later |
| 0001 | 227-232 | Car, 10 m ahead, 1.6 m right of centre | 1.4 s | 3.5 m right, 1.0 s later |
| 0004 | 14-16 | Van, 14 m ahead, 1.1 m left of centre | 1.5 s | 8.3 m left, 0.7 s later |
| 0004 | 23-25 | Car, 12 m ahead, 1.5 m left of centre | 1.0 s | 6.4 m left, 0.5 s later |
| 0004 | 29-30 | Car, 16 m ahead, 0.9 m left of centre | 1.3 s | 7.2 m left, 0.7 s later |
| 0004 | 33-34 | Car, 24 m ahead, 1.8 m left of centre | 2.0 s | 8.4 m left, 1.2 s later |
| 0007 | 53-53 | Car, 14 m ahead, 1.5 m right of centre | 2.4 s | 3.2 m right, 1.9 s later |
| 0009 | 133-137 | Car, 11 m ahead, 1.5 m left of centre | 1.7 s | 5.3 m left, 1.2 s later |
| 0009 | 145-149 | Car, 11 m ahead, 1.5 m left of centre | 1.6 s | 3.7 m left, 1.5 s later |
| 0010 | 269-272 | Car, 49 m ahead, 1.6 m left of centre | 1.5 s | 4.1 m left, 1.5 s later |
| 0013 | 283-283 | Pedestrian, 17 m ahead, 1.7 m right of centre | 2.5 s | 2.5 m right, 2.1 s later |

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
