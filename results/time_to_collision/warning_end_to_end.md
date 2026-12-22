# The collision warning end to end on KITTI tracking

Generated 2026-12-22 09:02 UTC by `scripts/evaluate_kitti_fcw.py`. 21 training sequences, 8008 images at 10 Hz (13.3 min). Boxes from D-FINE, occluders from SegFormer, horizon and camera height estimated online; the labels are used only for scoring. Events, hits and false warnings are defined as in `ttc_kitti_tracking.md`.

## Warning

| Boxes | Field of view | Events | Hit | Median delay | Warnings shown | True | At true caution | False | False / hour |
|---|---|---|---|---|---|---|---|---|---|
| detector | given | 26 | 23 (88%) | +0.1 s | 37 | 17 | 2 | 18 | 80.9 |
| detector | unknown | 26 | 23 (88%) | -0.1 s | 38 | 17 | 2 | 19 | 85.4 |
| labelled | given | 26 | 23 (88%) | -0.1 s | 24 | 15 | 3 | 6 | 27.0 |
| labelled + noise | given | 26 | 23 (88%) | -0.5 s | 32 | 16 | 5 | 11 | 49.6 |
| labelled | unknown | 26 | 23 (88%) | -0.1 s | 21 | 15 | 2 | 4 | 18.0 |
| labelled + noise | unknown | 26 | 23 (88%) | -0.5 s | 34 | 16 | 4 | 14 | 63.1 |

### Field of view given

Level shown per frame (rows: ground truth):

| | clear | caution | warning |
|---|---|---|---|
| clear | 6598 | 407 | 464 |
| caution | 128 | 132 | 78 |
| warning | 8 | 26 | 167 |

False warnings (18):

| Drive | Frames | Shown | What was there |
|---|---|---|---|
| 0000 | 39-57 | bicycle at 7 m, TTC 1.9 s | no labelled object under the box |
| 0000 | 97-106 | person at 8 m, TTC 2.5 s | no labelled object under the box |
| 0002 | 49-59 | person at 62 m, TTC 2.4 s | no labelled object under the box |
| 0004 | 188-205 | person at 23 m, TTC 2.3 s | Cyclist, 27 m ahead, 2.3 m right of centre, true TTC 1.9 s |
| 0007 | 2-14 | car at 8 m, TTC 1.0 s | Car, 9 m ahead, 2.1 m left of centre, true TTC 1.0 s |
| 0007 | 100-117 | car at 34 m, TTC 2.4 s | no labelled object under the box |
| 0007 | 120-132 | car at 15 m, TTC 1.6 s | Car, 20 m ahead, 2.9 m right of centre, mostly hidden, true TTC 2.2 s |
| 0007 | 333-342 | train at 10 m, TTC 2.2 s | no labelled object under the box |
| 0007 | 387-403 | car at 19 m, TTC 2.4 s | Car, 19 m ahead, 2.1 m right of centre, true TTC 2.2 s |
| 0008 | 156-185 | person at 26 m, TTC 2.5 s | no labelled object under the box |
| 0014 | 77-86 | car at 13 m, TTC 0.8 s | Car, 23 m ahead, 4.3 m right of centre, true TTC 3.5 s |
| 0019 | 304-320 | person at 13 m, TTC 2.1 s | no labelled object under the box |
| 0019 | 369-380 | person at 7 m, TTC 2.2 s | Pedestrian, 5 m ahead, 1.2 m left of centre, true TTC 6.9 s |
| 0019 | 507-516 | bicycle at 4 m, TTC 2.4 s | no labelled object under the box |
| 0019 | 673-682 | car at 13 m, TTC 2.3 s | Pedestrian, 15 m ahead, 2.4 m left of centre, not closing |
| 0019 | 718-728 | car at 24 m, TTC 2.2 s | no labelled object under the box |
| 0019 | 804-814 | bicycle at 13 m, TTC 2.3 s | no labelled object under the box |
| 0019 | 872-883 | person at 1 m, TTC 2.4 s | no labelled object under the box |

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
| clear | 6576 | 409 | 484 |
| caution | 130 | 129 | 79 |
| warning | 7 | 24 | 170 |

False warnings (19):

| Drive | Frames | Shown | What was there |
|---|---|---|---|
| 0000 | 39-57 | bicycle at 6 m, TTC 1.9 s | no labelled object under the box |
| 0000 | 97-106 | person at 7 m, TTC 2.5 s | no labelled object under the box |
| 0002 | 49-59 | person at 52 m, TTC 2.4 s | no labelled object under the box |
| 0004 | 188-205 | person at 20 m, TTC 2.3 s | Cyclist, 27 m ahead, 2.3 m right of centre, true TTC 1.9 s |
| 0007 | 2-14 | car at 7 m, TTC 1.0 s | Car, 9 m ahead, 2.1 m left of centre, true TTC 1.0 s |
| 0007 | 100-117 | car at 29 m, TTC 2.4 s | no labelled object under the box |
| 0007 | 120-133 | car at 13 m, TTC 1.6 s | Car, 20 m ahead, 2.9 m right of centre, mostly hidden, true TTC 2.2 s |
| 0007 | 333-342 | train at 8 m, TTC 2.2 s | no labelled object under the box |
| 0007 | 387-403 | car at 16 m, TTC 2.4 s | Car, 19 m ahead, 2.1 m right of centre, true TTC 2.2 s |
| 0008 | 156-185 | person at 23 m, TTC 2.5 s | no labelled object under the box |
| 0014 | 76-87 | car at 11 m, TTC 0.7 s | Car, 23 m ahead, 4.6 m right of centre, true TTC 3.8 s |
| 0018 | 252-262 | car at 34 m, TTC 2.5 s | Car, 37 m ahead, 0.3 m right of centre, mostly hidden, true TTC 11.6 s |
| 0019 | 304-320 | person at 12 m, TTC 2.1 s | no labelled object under the box |
| 0019 | 369-380 | person at 6 m, TTC 2.2 s | Pedestrian, 5 m ahead, 1.2 m left of centre, true TTC 6.9 s |
| 0019 | 506-516 | bicycle at 4 m, TTC 2.5 s | no labelled object under the box |
| 0019 | 673-682 | car at 10 m, TTC 2.3 s | Pedestrian, 15 m ahead, 2.4 m left of centre, not closing |
| 0019 | 718-728 | car at 20 m, TTC 2.2 s | no labelled object under the box |
| 0019 | 803-814 | bicycle at 11 m, TTC 2.5 s | no labelled object under the box |
| 0019 | 872-882 | person at 1 m, TTC 2.4 s | no labelled object under the box |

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
| given | vehicles | 93% / 10% / +9% (n=3488) | 83% / 16% / +12% (n=3580) | 57% / 19% / +10% (n=3180) |
| given | vehicles, in the lane | 100% / 13% / +11% (n=88) | 86% / 25% / +23% (n=228) | 54% / 14% / +7% (n=499) |
| given | people, cyclists | 67% / 23% / +23% (n=671) | 60% / 20% / +19% (n=1388) | 28% / 23% / -1% (n=2030) |
| given | people, cyclists, in the lane | 72% / 18% / +18% (n=29) | 61% / 25% / +25% (n=227) | 18% / 20% / +7% (n=685) |
| unknown | vehicles | 93% / 10% / +9% (n=3488) | 83% / 16% / +11% (n=3580) | 58% / 19% / +10% (n=3180) |
| unknown | vehicles, in the lane | 100% / 13% / +12% (n=88) | 86% / 24% / +22% (n=228) | 55% / 12% / +7% (n=499) |
| unknown | people, cyclists | 67% / 22% / +21% (n=671) | 60% / 19% / +17% (n=1388) | 28% / 24% / -2% (n=2030) |
| unknown | people, cyclists, in the lane | 72% / 17% / +17% (n=29) | 60% / 25% / +25% (n=227) | 18% / 22% / +7% (n=685) |

## Distance to vehicles

Median error by true distance, on the tracked (filtered) range; share of labelled vehicles with one.

| Field of view | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|
| given | 8%, bias +1% (100% of 1446) | 6%, bias +1% (99% of 3982) | 7%, bias +2% (95% of 7769) | 9%, bias +3% (95% of 5127) |
| unknown | 15%, bias -14% (100% of 1446) | 14%, bias -14% (99% of 3982) | 14%, bias -13% (95% of 7769) | 14%, bias -12% (95% of 5127) |
