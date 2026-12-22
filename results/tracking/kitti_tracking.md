# The tracker on KITTI tracking

Generated 2026-12-22 09:06 UTC by `scripts/evaluate_kitti_tracking.py`: 21 drives, D-FINE's boxes, the middle 2:1 part of the image. HOTA, DetA, AssA, MOTA and IDF1 in %.

## Cars

489 objects in 18689 labelled boxes. Found at IoU 0.5: 89.8%, precision 89.0%.

| | HOTA | DetA | AssA | MOTA | IDF1 | Id switches | Breaks | Mostly tracked | Mostly lost |
|---|---|---|---|---|---|---|---|---|---|
| The tracker | 69.9 | 66.3 | 74.5 | 78.0 | 84.6 | 140 | 187 | 372 of 489 | 26 |
| Same boxes, perfect identities | 72.4 | 66.3 | 79.9 | 78.8 | 89.5 | 0 | 193 | 371 of 489 | 24 |
| Without the low-score boxes | 70.3 | 67.2 | 74.5 | 79.6 | 85.3 | 132 | 200 | 366 of 489 | 27 |
| Without enlarging small boxes to match them | 69.8 | 66.4 | 74.3 | 78.0 | 84.3 | 162 | 191 | 372 of 489 | 26 |
| Without predicting where a box will be | 69.9 | 66.0 | 74.9 | 77.4 | 85.0 | 181 | 196 | 372 of 489 | 24 |
| Without picking up objects lost for up to 1.5 s | 69.4 | 66.3 | 73.6 | 77.9 | 83.7 | 153 | 181 | 373 of 489 | 26 |
| Without all four | 69.2 | 67.1 | 72.4 | 79.1 | 82.9 | 243 | 223 | 362 of 489 | 27 |

Id switches: 48 old id moved to a neighbour, 16 two tracks on the object, 17 old id on nothing labelled, 41 mostly hidden in between, 18 other.

| Drive | 0000 | 0001 | 0002 | 0003 | 0004 | 0005 | 0006 | 0007 | 0008 | 0009 | 0010 | 0011 | 0012 | 0013 | 0014 | 0015 | 0016 | 0017 | 0018 | 0019 | 0020 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HOTA | 52 | 66 | 56 | 78 | 80 | 82 | 79 | 73 | 83 | 63 | 86 | 67 | 79 | 47 | 60 | 49 | 37 | - | 79 | 61 | 71 |
| Id switches | 5 | 15 | 9 | 2 | 23 | 1 | 1 | 20 | 1 | 15 | 0 | 17 | 1 | 0 | 9 | 3 | 3 | - | 3 | 6 | 6 |

## Pedestrians

152 objects in 8485 labelled boxes. Found at IoU 0.5: 75.8%, precision 60.7%.

| | HOTA | DetA | AssA | MOTA | IDF1 | Id switches | Breaks | Mostly tracked | Mostly lost |
|---|---|---|---|---|---|---|---|---|---|
| The tracker | 45.7 | 39.7 | 54.1 | 25.4 | 60.6 | 105 | 322 | 90 of 152 | 11 |
| Same boxes, perfect identities | 48.0 | 39.9 | 59.6 | 27.0 | 67.5 | 0 | 383 | 90 of 152 | 10 |
| Without the low-score boxes | 48.3 | 43.9 | 54.8 | 41.7 | 65.2 | 96 | 335 | 87 of 152 | 12 |
| Without enlarging small boxes to match them | 46.8 | 41.1 | 55.0 | 30.6 | 61.8 | 103 | 328 | 89 of 152 | 12 |
| Without predicting where a box will be | 43.8 | 39.9 | 49.4 | 25.3 | 58.8 | 152 | 350 | 89 of 152 | 12 |
| Without picking up objects lost for up to 1.5 s | 45.8 | 40.0 | 54.1 | 27.0 | 60.2 | 111 | 321 | 89 of 152 | 12 |
| Without all four | 45.0 | 44.3 | 47.3 | 43.3 | 59.5 | 179 | 336 | 82 of 152 | 17 |
| The tracker, riders counted as false pedestrians | 45.1 | 38.8 | 54.1 | 21.8 | 59.7 | 105 | 322 | 90 of 152 | 11 |

Id switches: 43 old id moved to a neighbour, 20 two tracks on the object, 4 old id on nothing labelled, 28 mostly hidden in between, 10 other.

| Drive | 0000 | 0001 | 0002 | 0003 | 0004 | 0005 | 0006 | 0007 | 0008 | 0009 | 0010 | 0011 | 0012 | 0013 | 0014 | 0015 | 0016 | 0017 | 0018 | 0019 | 0020 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HOTA | 5 | 31 | 72 | - | 28 | - | - | 44 | - | 9 | 39 | 49 | 39 | 59 | 22 | 41 | 47 | 54 | - | 43 | - |
| Id switches | 0 | 0 | 0 | - | 2 | - | - | 0 | - | 0 | 0 | 0 | 0 | 2 | 3 | 14 | 26 | 13 | - | 45 | - |
