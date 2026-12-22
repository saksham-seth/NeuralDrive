# The collision warning end to end on KITTI tracking

Generated 2026-12-22 18:51 UTC by `scripts/evaluate_kitti_fcw.py`. 21 training sequences, 8008 images at 10 Hz (13.3 min). Boxes from D-FINE, occluders from SegFormer, horizon and camera height estimated online; the labels are used only for scoring. Events, hits and false warnings are defined as in `ttc_kitti_tracking.md`. In brackets: events and hits if objects that only cross the lane count as events too.

## Warning

| Boxes | Field of view | Events | Hit | Median delay | Warnings shown | True | At true caution | False | False / hour |
|---|---|---|---|---|---|---|---|---|---|
| detector | given | 12 (26) | 11 (14) | +0.0 s | 28 | 11 | 2 | 15 | 67.4 |
| detector | unknown | 12 (26) | 11 (14) | -0.1 s | 30 | 11 | 2 | 17 | 76.4 |
| labelled | given | 12 (26) | 11 (15) | -0.2 s | 22 | 11 | 2 | 9 | 40.6 |
| labelled + noise | given | 12 (26) | 11 (15) | -0.3 s | 29 | 10 | 3 | 16 | 72.1 |
| labelled | unknown | 12 (26) | 11 (15) | -0.2 s | 21 | 11 | 2 | 8 | 36.1 |
| labelled + noise | unknown | 12 (26) | 11 (15) | -0.2 s | 32 | 10 | 3 | 19 | 85.6 |

### Field of view given

Level shown per frame (rows: ground truth):

| | clear | caution | warning |
|---|---|---|---|
| clear | 7036 | 311 | 408 |
| caution | 55 | 55 | 34 |
| warning | 6 | 5 | 98 |

False warnings (15):

| Drive | Frames | Shown | What was there |
|---|---|---|---|
| 0000 | 39-57 | bicycle at 6 m, TTC 1.9 s | no labelled object under the box |
| 0001 | 62-72 | car at 26 m, TTC 2.5 s | Car, 29 m ahead, 2.4 m right of centre, true TTC 2.5 s |
| 0004 | 188-207 | person at 29 m, TTC 2.3 s | Cyclist, 27 m ahead, 2.3 m right of centre, true TTC 1.9 s |
| 0007 | 5-14 | car at 6 m, TTC 0.7 s | Car, 6 m ahead, 2.2 m left of centre, true TTC 0.7 s |
| 0007 | 95-133 | car at 43 m, TTC 2.3 s | no labelled object under the box |
| 0007 | 151-164 | car at 24 m, TTC 2.5 s | Car, 23 m ahead, 2.2 m right of centre, true TTC 2.5 s |
| 0007 | 387-397 | car at 19 m, TTC 2.5 s | Car, 19 m ahead, 2.1 m right of centre, true TTC 2.2 s |
| 0007 | 520-529 | car at 17 m, TTC 2.2 s | Car, 17 m ahead, 2.5 m right of centre, mostly hidden, true TTC 2.2 s |
| 0008 | 156-185 | person at 20 m, TTC 2.5 s | no labelled object under the box |
| 0019 | 306-320 | person at 13 m, TTC 1.2 s | no labelled object under the box |
| 0019 | 370-379 | person at 7 m, TTC 2.5 s | Pedestrian, 9 m ahead, 1.7 m left of centre, mostly hidden, true TTC 8.1 s |
| 0019 | 471-486 | bicycle at 16 m, TTC 1.8 s | no labelled object under the box |
| 0019 | 491-502 | bicycle at 10 m, TTC 1.8 s | no labelled object under the box |
| 0019 | 504-515 | bicycle at 5 m, TTC 2.5 s | no labelled object under the box |
| 0019 | 802-814 | bicycle at 14 m, TTC 2.3 s | no labelled object under the box |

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
| clear | 7033 | 285 | 437 |
| caution | 57 | 52 | 35 |
| warning | 6 | 4 | 99 |

False warnings (17):

| Drive | Frames | Shown | What was there |
|---|---|---|---|
| 0000 | 39-57 | bicycle at 5 m, TTC 1.9 s | no labelled object under the box |
| 0001 | 62-72 | car at 22 m, TTC 2.5 s | Car, 29 m ahead, 2.4 m right of centre, true TTC 2.5 s |
| 0002 | 113-126 | car at 36 m, TTC 1.3 s | no labelled object under the box |
| 0004 | 188-207 | person at 25 m, TTC 2.3 s | Cyclist, 27 m ahead, 2.3 m right of centre, true TTC 1.9 s |
| 0007 | 5-14 | car at 5 m, TTC 0.7 s | Car, 6 m ahead, 2.2 m left of centre, true TTC 0.7 s |
| 0007 | 95-133 | car at 37 m, TTC 2.3 s | no labelled object under the box |
| 0007 | 151-164 | car at 21 m, TTC 2.5 s | Car, 23 m ahead, 2.2 m right of centre, true TTC 2.5 s |
| 0007 | 387-397 | car at 16 m, TTC 2.5 s | Car, 19 m ahead, 2.1 m right of centre, true TTC 2.2 s |
| 0007 | 520-530 | car at 15 m, TTC 2.2 s | Car, 17 m ahead, 2.5 m right of centre, mostly hidden, true TTC 2.2 s |
| 0008 | 156-185 | person at 18 m, TTC 2.5 s | no labelled object under the box |
| 0015 | 75-84 | person at 6 m, TTC 2.3 s | Pedestrian, 10 m ahead, 2.3 m left of centre, true TTC 3.4 s |
| 0019 | 306-320 | person at 11 m, TTC 1.2 s | no labelled object under the box |
| 0019 | 369-379 | person at 7 m, TTC 2.5 s | Pedestrian, 5 m ahead, 1.2 m left of centre, true TTC 6.9 s |
| 0019 | 471-486 | bicycle at 13 m, TTC 1.8 s | no labelled object under the box |
| 0019 | 491-502 | bicycle at 9 m, TTC 1.8 s | no labelled object under the box |
| 0019 | 504-516 | bicycle at 4 m, TTC 2.5 s | no labelled object under the box |
| 0019 | 802-814 | bicycle at 12 m, TTC 2.2 s | no labelled object under the box |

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
| given | vehicles | 93% / 8% / +6% (n=3488) | 85% / 12% / +7% (n=3580) | 62% / 15% / +7% (n=3180) |
| given | vehicles, in the lane | 100% / 16% / +13% (n=88) | 90% / 18% / +15% (n=228) | 61% / 13% / +4% (n=499) |
| given | people, cyclists | 64% / 20% / +19% (n=671) | 60% / 17% / +14% (n=1388) | 27% / 22% / +4% (n=2030) |
| given | people, cyclists, in the lane | 72% / 18% / +18% (n=29) | 61% / 24% / +24% (n=227) | 19% / 16% / +9% (n=685) |
| unknown | vehicles | 93% / 8% / +6% (n=3488) | 85% / 12% / +6% (n=3580) | 63% / 15% / +7% (n=3180) |
| unknown | vehicles, in the lane | 100% / 16% / +13% (n=88) | 90% / 18% / +15% (n=228) | 61% / 13% / +4% (n=499) |
| unknown | people, cyclists | 65% / 20% / +20% (n=671) | 59% / 16% / +14% (n=1388) | 27% / 21% / +3% (n=2030) |
| unknown | people, cyclists, in the lane | 72% / 18% / +18% (n=29) | 61% / 20% / +20% (n=227) | 19% / 16% / +9% (n=685) |

## Distance to vehicles

Median error by true distance, on the tracked (filtered) range; share of labelled vehicles with one.

| Field of view | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|
| given | 7%, bias -0% (100% of 1446) | 6%, bias +1% (99% of 3982) | 5%, bias +1% (95% of 7769) | 6%, bias +3% (95% of 5127) |
| unknown | 16%, bias -15% (100% of 1446) | 14%, bias -14% (99% of 3982) | 14%, bias -13% (95% of 7769) | 13%, bias -12% (95% of 5127) |
