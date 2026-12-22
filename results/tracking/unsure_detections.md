# How long unsure detections may keep a track going

Generated 2026-12-22 09:13 UTC by `scripts/study_unsure_detections.py` on the KITTI tracking drives, with the detector's boxes. HOTA and MOTA in %.

## Chosen on the even-numbered drives: confident boxes only

| Setting | Mean HOTA | Cars: HOTA / MOTA / id switches | Pedestrians | Warning events caught | False warnings |
|---|---|---|---|---|---|
| score 0.1+, no limit (old) | 57.95 | 72.6 / 84.4 / 61 | 43.3 / 2.5 / 31 | 7 of 7 | 6 |
| score 0.1+, at most 1.0 s | 58.13 | 72.7 / 84.6 / 62 | 43.6 / 4.9 / 31 | 7 of 7 | 6 |
| score 0.1+, at most 0.5 s | 58.15 | 72.6 / 84.5 / 62 | 43.7 / 7.5 / 31 | 7 of 7 | 6 |
| score 0.1+, at most 0.3 s | 58.35 | 72.5 / 84.6 / 64 | 44.2 / 11.1 / 31 | 7 of 7 | 6 |
| score 0.2+, no limit | 58.70 | 72.9 / 84.8 / 61 | 44.5 / 12.3 / 31 | 7 of 7 | 6 |
| score 0.2+, at most 1.0 s | 58.69 | 72.9 / 84.8 / 61 | 44.5 / 12.3 / 31 | 7 of 7 | 7 |
| score 0.2+, at most 0.5 s | 58.68 | 72.7 / 84.4 / 60 | 44.7 / 13.2 / 31 | 7 of 7 | 7 |
| score 0.2+, at most 0.3 s | 58.73 | 72.7 / 84.7 / 62 | 44.8 / 14.1 / 31 | 7 of 7 | 7 |
| score 0.3+, no limit | 58.56 | 72.9 / 85.0 / 61 | 44.2 / 16.9 / 30 | 7 of 7 | 5 |
| score 0.3+, at most 1.0 s | 58.55 | 72.9 / 85.0 / 61 | 44.2 / 16.9 / 30 | 7 of 7 | 5 |
| score 0.3+, at most 0.5 s | 58.53 | 72.8 / 84.9 / 63 | 44.2 / 17.0 / 30 | 7 of 7 | 5 |
| score 0.3+, at most 0.3 s | 58.57 | 72.9 / 85.0 / 61 | 44.2 / 17.1 / 30 | 7 of 7 | 5 |
| confident boxes only | 58.85 | 73.1 / 85.0 / 61 | 44.6 / 23.2 / 31 | 7 of 7 | 5 |

Tested on the odd-numbered drives:

| Setting | Mean HOTA | Cars: HOTA / MOTA / id switches | Pedestrians | Warning events caught | False warnings |
|---|---|---|---|---|---|
| score 0.1+, no limit (old) | 56.79 | 67.2 / 71.6 / 79 | 46.3 / 31.4 / 74 | 16 of 19 | 12 |
| confident boxes only | 58.48 | 67.7 / 74.3 / 71 | 49.3 / 46.5 / 65 | 16 of 19 | 9 |

## Chosen on the odd-numbered drives: confident boxes only

| Setting | Mean HOTA | Cars: HOTA / MOTA / id switches | Pedestrians | Warning events caught | False warnings |
|---|---|---|---|---|---|
| score 0.1+, no limit (old) | 56.79 | 67.2 / 71.6 / 79 | 46.3 / 31.4 / 74 | 16 of 19 | 12 |
| score 0.1+, at most 1.0 s | 57.14 | 67.4 / 72.2 / 79 | 46.8 / 33.9 / 74 | 16 of 19 | 10 |
| score 0.1+, at most 0.5 s | 57.34 | 67.5 / 72.4 / 78 | 47.2 / 36.8 / 73 | 16 of 19 | 10 |
| score 0.1+, at most 0.3 s | 57.45 | 67.6 / 72.7 / 77 | 47.3 / 39.1 / 75 | 16 of 19 | 12 |
| score 0.2+, no limit | 57.27 | 67.3 / 73.0 / 68 | 47.3 / 37.3 / 66 | 16 of 19 | 11 |
| score 0.2+, at most 1.0 s | 57.71 | 67.9 / 73.2 / 68 | 47.6 / 38.5 / 66 | 16 of 19 | 11 |
| score 0.2+, at most 0.5 s | 57.80 | 67.9 / 73.4 / 66 | 47.7 / 39.2 / 67 | 16 of 19 | 11 |
| score 0.2+, at most 0.3 s | 57.94 | 68.0 / 73.5 / 67 | 47.9 / 40.6 / 67 | 16 of 19 | 12 |
| score 0.3+, no limit | 57.69 | 67.6 / 73.8 / 67 | 47.8 / 41.0 / 68 | 16 of 19 | 12 |
| score 0.3+, at most 1.0 s | 57.69 | 67.6 / 73.8 / 67 | 47.8 / 41.0 / 68 | 16 of 19 | 12 |
| score 0.3+, at most 0.5 s | 57.70 | 67.6 / 73.9 / 67 | 47.8 / 41.1 / 68 | 16 of 19 | 12 |
| score 0.3+, at most 0.3 s | 57.95 | 68.1 / 73.9 / 66 | 47.8 / 41.8 / 68 | 16 of 19 | 13 |
| confident boxes only | 58.48 | 67.7 / 74.3 / 71 | 49.3 / 46.5 / 65 | 16 of 19 | 9 |

Tested on the even-numbered drives:

| Setting | Mean HOTA | Cars: HOTA / MOTA / id switches | Pedestrians | Warning events caught | False warnings |
|---|---|---|---|---|---|
| score 0.1+, no limit (old) | 57.95 | 72.6 / 84.4 / 61 | 43.3 / 2.5 / 31 | 7 of 7 | 6 |
| confident boxes only | 58.85 | 73.1 / 85.0 / 61 | 44.6 / 23.2 / 31 | 7 of 7 | 5 |
