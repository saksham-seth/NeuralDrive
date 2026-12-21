# Contact offset (Cityscapes 3D train, 2975 images)

Median gap between the range from D-FINE's box and the range from the object's full 3D-box outline, same camera (Cityscapes' calibration), so calibration error cancels. Fitted on objects under 40 m; the gap by range bin shows it is a distance, not a scale. `models/geometry.CONTACT_OFFSET_M` holds the values the pipeline uses.

| Class | Pool | N | Offset (90% CI) | Labelled visible box | 0-10 m | 10-20 m | 20-40 m | 40+ m | In code |
|---|---|---|---|---|---|---|---|---|---|
| car | car | 6097 | 0.69 m (0.68-0.71) | 0.63 m | 0.71 m (n=673) | 0.65 m (n=1926) | 0.72 m (n=3498) | 0.56 m (n=1145) | 0.69 |
| truck | truck | 352 | 1.04 m (0.91-1.12) | 0.96 m | 1.10 m (n=21) | 0.87 m (n=102) | 1.13 m (n=229) | 1.21 m (n=228) | 1.04 |
| bus | bus+train | 140 | 1.56 m (1.22-1.83) | 1.27 m | - (n=8) | 1.62 m (n=36) | 1.60 m (n=96) | 1.90 m (n=103) | 1.56 |
| train | bus+train | 140 | 1.56 m (1.21-1.82) | 1.27 m | - (n=8) | 1.62 m (n=36) | 1.60 m (n=96) | 1.90 m (n=103) | 1.56 |
| motorcycle | motorcycle | 201 | 0.24 m (0.20-0.32) | 0.33 m | 0.40 m (n=22) | 0.22 m (n=91) | 0.17 m (n=88) | - (n=6) | 0.24 |
| bicycle | bicycle | 988 | 0.28 m (0.26-0.31) | 0.35 m | 0.23 m (n=86) | 0.25 m (n=410) | 0.33 m (n=492) | - (n=6) | 0.28 |
