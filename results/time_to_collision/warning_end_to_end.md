# The collision warning end to end on KITTI tracking

Generated 2026-12-22 07:48 UTC by `scripts/evaluate_kitti_fcw.py`. 21 training sequences, 8008 images at 10 Hz (13.3 min). Boxes from D-FINE, occluders from SegFormer, horizon and camera height estimated online; the labels are used only for scoring. Events, hits and false warnings are defined as in `ttc_kitti_tracking.md`.

## Warning

| Boxes | Field of view | Events | Hit | Median delay | Warnings shown | True | At true caution | False | False / hour |
|---|---|---|---|---|---|---|---|---|---|
| detector | given | 26 | 23 (88%) | +0.1 s | 43 | 18 | 3 | 22 | 98.9 |
| detector | unknown | 26 | 23 (88%) | +0.1 s | 44 | 18 | 3 | 23 | 103.4 |
| labelled | given | 26 | 23 (88%) | -0.1 s | 23 | 15 | 3 | 5 | 22.5 |
| labelled + noise | given | 26 | 23 (88%) | -0.5 s | 32 | 16 | 5 | 11 | 49.6 |
| labelled | unknown | 26 | 23 (88%) | -0.1 s | 20 | 15 | 2 | 3 | 13.5 |
| labelled + noise | unknown | 26 | 23 (88%) | -0.5 s | 34 | 16 | 4 | 14 | 63.1 |

### Field of view given

Level shown per frame (rows: ground truth):

| | clear | caution | warning |
|---|---|---|---|
| clear | 6510 | 425 | 534 |
| caution | 145 | 125 | 68 |
| warning | 9 | 29 | 163 |

False warnings (22):

| Drive | Frames | Shown | What was there |
|---|---|---|---|
| 0000 | 39-57 | bicycle at 7 m, TTC 1.9 s | no labelled object under the box |
| 0000 | 97-106 | person at 8 m, TTC 2.5 s | no labelled object under the box |
| 0002 | 49-59 | person at 62 m, TTC 2.4 s | no labelled object under the box |
| 0004 | 188-205 | person at 23 m, TTC 2.3 s | Cyclist, 27 m ahead, 2.3 m right of centre, true TTC 1.9 s |
| 0007 | 2-14 | car at 8 m, TTC 1.0 s | Car, 9 m ahead, 2.1 m left of centre, true TTC 1.0 s |
| 0007 | 100-117 | car at 34 m, TTC 2.4 s | no labelled object under the box |
| 0007 | 120-132 | car at 15 m, TTC 1.6 s | Car, 20 m ahead, 2.9 m right of centre, mostly hidden, true TTC 2.2 s |
| 0007 | 163-173 | person at 2 m, TTC 0.1 s | Pedestrian, 11 m ahead, 4.3 m left of centre, true TTC 1.1 s |
| 0007 | 333-342 | train at 10 m, TTC 2.2 s | no labelled object under the box |
| 0007 | 387-403 | car at 19 m, TTC 2.4 s | Car, 19 m ahead, 2.1 m right of centre, true TTC 2.2 s |
| 0008 | 156-185 | person at 26 m, TTC 2.5 s | no labelled object under the box |
| 0011 | 261-274 | car at 85 m, TTC 2.0 s | Car, 76 m ahead, 0.3 m right of centre, speed unknown |
| 0014 | 76-90 | car at 12 m, TTC 0.7 s | Car, 23 m ahead, 4.6 m right of centre, true TTC 3.8 s |
| 0016 | 104-113 | person at 13 m, TTC 2.5 s | no labelled object under the box |
| 0018 | 245-264 | car at 47 m, TTC 2.4 s | Car, 39 m ahead, 0.5 m right of centre, mostly hidden, true TTC 13.8 s |
| 0018 | 284-296 | car at 31 m, TTC 1.8 s | no labelled object under the box |
| 0019 | 304-320 | person at 13 m, TTC 1.5 s | no labelled object under the box |
| 0019 | 503-516 | person at 8 m, TTC 1.7 s | no labelled object under the box |
| 0019 | 673-682 | car at 15 m, TTC 2.2 s | Pedestrian, 15 m ahead, 2.4 m left of centre, not closing |
| 0019 | 804-814 | bicycle at 13 m, TTC 2.3 s | no labelled object under the box |
| 0019 | 872-883 | person at 1 m, TTC 2.4 s | no labelled object under the box |
| 0020 | 417-428 | car at 6 m, TTC 0.7 s | Car, 18 m ahead, 7.5 m left of centre, true TTC 2.2 s |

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
| clear | 6472 | 447 | 550 |
| caution | 146 | 122 | 70 |
| warning | 8 | 27 | 166 |

False warnings (23):

| Drive | Frames | Shown | What was there |
|---|---|---|---|
| 0000 | 39-57 | bicycle at 6 m, TTC 1.9 s | no labelled object under the box |
| 0000 | 97-106 | person at 7 m, TTC 2.5 s | no labelled object under the box |
| 0002 | 49-59 | person at 52 m, TTC 2.4 s | no labelled object under the box |
| 0004 | 188-205 | person at 20 m, TTC 2.3 s | Cyclist, 27 m ahead, 2.3 m right of centre, true TTC 1.9 s |
| 0007 | 2-14 | car at 7 m, TTC 1.0 s | Car, 9 m ahead, 2.1 m left of centre, true TTC 1.0 s |
| 0007 | 100-117 | car at 29 m, TTC 2.4 s | no labelled object under the box |
| 0007 | 120-133 | car at 13 m, TTC 1.6 s | Car, 20 m ahead, 2.9 m right of centre, mostly hidden, true TTC 2.2 s |
| 0007 | 163-173 | person at 1 m, TTC 0.1 s | Pedestrian, 11 m ahead, 4.3 m left of centre, true TTC 1.1 s |
| 0007 | 333-342 | train at 8 m, TTC 2.2 s | no labelled object under the box |
| 0007 | 387-403 | car at 16 m, TTC 2.4 s | Car, 19 m ahead, 2.1 m right of centre, true TTC 2.2 s |
| 0008 | 156-185 | person at 23 m, TTC 2.5 s | no labelled object under the box |
| 0011 | 260-274 | car at 84 m, TTC 2.4 s | no labelled object under the box |
| 0014 | 76-90 | car at 10 m, TTC 0.7 s | Car, 23 m ahead, 4.6 m right of centre, true TTC 3.8 s |
| 0016 | 104-113 | person at 11 m, TTC 2.5 s | no labelled object under the box |
| 0018 | 245-262 | car at 36 m, TTC 1.8 s | Car, 39 m ahead, 0.5 m right of centre, mostly hidden, true TTC 13.8 s |
| 0018 | 284-297 | car at 20 m, TTC 1.0 s | no labelled object under the box |
| 0019 | 304-320 | person at 12 m, TTC 1.5 s | no labelled object under the box |
| 0019 | 503-516 | person at 7 m, TTC 1.7 s | no labelled object under the box |
| 0019 | 673-682 | car at 12 m, TTC 2.2 s | Pedestrian, 15 m ahead, 2.4 m left of centre, not closing |
| 0019 | 803-814 | bicycle at 11 m, TTC 2.5 s | no labelled object under the box |
| 0019 | 872-882 | person at 1 m, TTC 2.4 s | no labelled object under the box |
| 0020 | 93-102 | car at 0 m, TTC 1.1 s | Car, 23 m ahead, 8.5 m left of centre, true TTC 7.4 s |
| 0020 | 417-427 | car at 4 m, TTC 0.7 s | Car, 18 m ahead, 7.5 m left of centre, true TTC 2.2 s |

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
| given | vehicles | 94% / 11% / +9% (n=3488) | 85% / 17% / +11% (n=3580) | 61% / 20% / +7% (n=3180) |
| given | vehicles, in the lane | 100% / 17% / +10% (n=88) | 87% / 27% / +24% (n=228) | 57% / 14% / +5% (n=499) |
| given | people, cyclists | 68% / 23% / +19% (n=619) | 62% / 21% / +18% (n=1272) | 29% / 24% / -1% (n=1986) |
| given | people, cyclists, in the lane | 72% / 18% / +18% (n=29) | 61% / 25% / +25% (n=227) | 18% / 19% / +7% (n=685) |
| unknown | vehicles | 94% / 10% / +9% (n=3488) | 85% / 17% / +10% (n=3580) | 62% / 20% / +6% (n=3180) |
| unknown | vehicles, in the lane | 100% / 18% / +12% (n=88) | 86% / 26% / +23% (n=228) | 58% / 13% / +5% (n=499) |
| unknown | people, cyclists | 68% / 23% / +19% (n=619) | 61% / 20% / +17% (n=1272) | 29% / 24% / -2% (n=1986) |
| unknown | people, cyclists, in the lane | 72% / 17% / +17% (n=29) | 60% / 25% / +25% (n=227) | 18% / 21% / +7% (n=685) |

## Distance to vehicles

Median error by true distance, on the tracked (filtered) range; share of labelled vehicles with one.

| Field of view | 0-10 m | 10-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|
| given | 8%, bias +1% (100% of 1446) | 6%, bias +1% (99% of 3982) | 7%, bias +2% (95% of 7769) | 9%, bias +3% (95% of 5127) |
| unknown | 15%, bias -14% (100% of 1446) | 14%, bias -14% (99% of 3982) | 14%, bias -13% (95% of 7769) | 15%, bias -12% (95% of 5127) |
