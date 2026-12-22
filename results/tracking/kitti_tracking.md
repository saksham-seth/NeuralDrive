# The tracker on KITTI tracking

Generated 2026-12-22 15:52 UTC by `scripts/evaluate_kitti_tracking.py`: 21 drives, D-FINE's boxes, the middle 2:1 part of the image. HOTA, DetA, AssA, MOTA and IDF1 in %.

## Cars

489 objects in 18689 labelled boxes. Found at IoU 0.5: 89.4%, precision 90.8%.

| | HOTA | DetA | AssA | MOTA | IDF1 | Id switches | Breaks | Mostly tracked | Mostly lost |
|---|---|---|---|---|---|---|---|---|---|
| The tracker | 70.3 | 67.2 | 74.5 | 79.6 | 85.3 | 132 | 200 | 366 of 489 | 27 |
| Same boxes, perfect identities | 72.8 | 67.2 | 79.8 | 80.4 | 90.1 | 0 | 206 | 365 of 489 | 25 |
| With low-score boxes, as before | 69.9 | 66.3 | 74.5 | 78.0 | 84.6 | 140 | 187 | 372 of 489 | 26 |
| Without enlarging small boxes to match them | 69.9 | 67.2 | 73.7 | 79.5 | 84.1 | 166 | 203 | 366 of 489 | 27 |
| Without predicting where a box will be | 70.3 | 66.9 | 74.7 | 79.0 | 85.7 | 199 | 211 | 363 of 489 | 25 |
| Without picking up objects lost for up to 1.5 s | 69.9 | 67.2 | 73.6 | 79.6 | 84.1 | 156 | 191 | 366 of 489 | 28 |
| Without the last three | 69.2 | 67.1 | 72.4 | 79.1 | 82.9 | 243 | 223 | 362 of 489 | 27 |

Id switches: 40 old id moved to a neighbour, 9 two tracks on the object, 16 old id on nothing labelled, 45 mostly hidden in between, 22 other.

| Drive | 0000 | 0001 | 0002 | 0003 | 0004 | 0005 | 0006 | 0007 | 0008 | 0009 | 0010 | 0011 | 0012 | 0013 | 0014 | 0015 | 0016 | 0017 | 0018 | 0019 | 0020 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HOTA | 54 | 68 | 58 | 79 | 81 | 82 | 79 | 73 | 83 | 64 | 86 | 68 | 84 | 50 | 59 | 50 | 38 | - | 79 | 57 | 72 |
| Id switches | 5 | 11 | 8 | 1 | 23 | 5 | 1 | 20 | 1 | 11 | 0 | 14 | 0 | 0 | 9 | 3 | 3 | - | 3 | 6 | 8 |

## Pedestrians

152 objects in 8485 labelled boxes. Found at IoU 0.5: 74.9%, precision 70.0%.

| | HOTA | DetA | AssA | MOTA | IDF1 | Id switches | Breaks | Mostly tracked | Mostly lost |
|---|---|---|---|---|---|---|---|---|---|
| The tracker | 48.3 | 43.9 | 54.8 | 41.7 | 65.2 | 96 | 335 | 87 of 152 | 12 |
| Same boxes, perfect identities | 50.4 | 44.1 | 59.4 | 42.9 | 72.4 | 0 | 399 | 87 of 152 | 11 |
| With low-score boxes, as before | 45.7 | 39.7 | 54.2 | 25.4 | 60.6 | 105 | 322 | 90 of 152 | 11 |
| Without enlarging small boxes to match them | 48.3 | 44.2 | 54.5 | 42.4 | 64.7 | 101 | 329 | 88 of 152 | 13 |
| Without predicting where a box will be | 46.0 | 43.6 | 49.9 | 40.5 | 61.6 | 151 | 347 | 85 of 152 | 12 |
| Without picking up objects lost for up to 1.5 s | 47.6 | 44.2 | 53.0 | 42.9 | 63.2 | 114 | 326 | 85 of 152 | 12 |
| Without the last three | 45.0 | 44.3 | 47.3 | 43.3 | 59.5 | 179 | 336 | 82 of 152 | 17 |
| The tracker, riders counted as false pedestrians | 47.6 | 42.7 | 54.8 | 38.1 | 64.1 | 96 | 335 | 87 of 152 | 12 |

Id switches: 33 old id moved to a neighbour, 10 two tracks on the object, 2 old id on nothing labelled, 35 mostly hidden in between, 16 other.

| Drive | 0000 | 0001 | 0002 | 0003 | 0004 | 0005 | 0006 | 0007 | 0008 | 0009 | 0010 | 0011 | 0012 | 0013 | 0014 | 0015 | 0016 | 0017 | 0018 | 0019 | 0020 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HOTA | 5 | 33 | 70 | - | 30 | - | - | 51 | - | 9 | 42 | 55 | 24 | 65 | 25 | 39 | 47 | 60 | - | 45 | - |
| Id switches | 0 | 0 | 0 | - | 2 | - | - | 0 | - | 0 | 0 | 0 | 0 | 2 | 4 | 12 | 25 | 12 | - | 39 | - |
