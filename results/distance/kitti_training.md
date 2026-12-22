# KITTI range evaluation (7481 training frames)

Camera: true height 1.65 m, true HFOV per set-up below; prior HFOV 90 deg and height 1.35 m. Objects: KITTI moderate, inside the pipeline's 2:1 centre crop (the middle 750 px of a 1242 px-wide frame).

Images not downloaded: image sizes come from the label boxes of each calibration group (1242x375 for 6057 frames, 1224x370 for 770 frames, 1239x374 for 358 frames, 1241x376 for 296 frames).

Camera set-ups (one per recording day). Cells: horizon row in the 256x512 model frame / camera height. Road plane: fitted to the set-up's vehicle 3D labels. Level: the principal point at the nominal 1.65 m (what 'level' uses).

| Set-up (fx) | Image | True HFOV | Frames | Road plane (labels) | Level |
|---|---|---|---|---|---|
| 721.5 | 1242x375 | 81.4 deg | 6057 | 120.1 / 1.64 m (pitch +0.24 deg) | 118.0 / 1.65 m |
| 707.0 | 1224x370 | 81.8 deg | 770 | 116.8 / 1.71 m (pitch -0.95 deg) | 124.9 / 1.65 m |
| 718.3 | 1239x374 | 81.5 deg | 358 | 114.5 / 1.72 m (pitch -1.14 deg) | 124.2 / 1.65 m |
| 718.9 | 1241x376 | 81.6 deg | 296 | 120.2 / 1.67 m (pitch -0.69 deg) | 126.1 / 1.65 m |

Online calibration per drive: 141 drives, each run as a video (its frames in time order, one estimator). 50 drives have at least 30 vehicle labels and their own road plane, which 'oracle' uses (the others use their day's). Error of each drive's final estimate against its road plane (median / 90th percentile over drives):

| Mode | Horizon row error (model px) | Camera height error (m) |
|---|---|---|
| prior_horizon | 6.4 / 10.2 | 0.32 / 0.49 |
| prior_selfcal | 1.5 / 8.2 | 0.09 / 0.44 |
| truefov_horizon | 6.4 / 10.2 | 0.32 / 0.49 |
| truefov_selfcal | 1.5 / 8.2 | 0.09 / 0.44 |

Sideways slope of the road against the camera, from the 3D labels of the 37 drives with at least 60 vehicles spread over 5 m: median 1.3 deg. The calibration (truefov_selfcal) fits a tilt in 21 of them, with the right sign in 19 and a median error of 0.4 deg (taking those roads as level: 1.4 deg).


## Vehicles

| Mode | Range bin | N | Median abs. error | Median AbsRel | Median bias | Within 1 sigma | Within 2 sigma | No range |
|---|---|---|---|---|---|---|---|---|
| oracle | all | 13749 | 1.51 m | 6.4% | +1.0% | 35.6% | 61.5% | 0.1% |
| oracle | 0-10 m | 957 | 0.32 m | 3.8% | +1.7% | 51.7% | 77.6% | 0.0% |
| oracle | 10-20 m | 3631 | 0.74 m | 4.9% | +0.9% | 41.7% | 70.8% | 0.0% |
| oracle | 20-40 m | 7119 | 2.02 m | 7.0% | +0.5% | 32.5% | 57.8% | 0.0% |
| oracle | 40+ m | 2042 | 5.39 m | 10.8% | +2.3% | 28.0% | 50.5% | 0.7% |
| level | all | 13749 | 2.38 m | 10.3% | -2.4% | 23.5% | 42.3% | 0.1% |
| level | 0-10 m | 957 | 0.40 m | 4.9% | +0.7% | 41.8% | 71.4% | 0.0% |
| level | 10-20 m | 3631 | 1.01 m | 7.0% | -1.1% | 30.9% | 54.7% | 0.0% |
| level | 20-40 m | 7119 | 3.45 m | 12.4% | -3.3% | 19.4% | 35.9% | 0.1% |
| level | 40+ m | 2042 | 8.65 m | 17.8% | -9.4% | 15.6% | 29.1% | 0.4% |
| prior | all | 13749 | 3.05 m | 16.6% | -7.3% | 17.8% | 34.7% | 1.0% |
| prior | 0-10 m | 957 | 1.73 m | 21.4% | -21.4% | 0.3% | 2.1% | 0.0% |
| prior | 10-20 m | 3631 | 2.31 m | 16.2% | -15.9% | 10.5% | 22.0% | 0.0% |
| prior | 20-40 m | 7119 | 3.76 m | 13.7% | -1.2% | 24.4% | 45.1% | 0.2% |
| prior | 40+ m | 2042 | 14.61 m | 32.6% | +27.8% | 15.9% | 36.3% | 5.8% |
| prior_horizon | all | 13749 | 3.64 m | 18.3% | -15.5% | 13.7% | 27.4% | 0.2% |
| prior_horizon | 0-10 m | 957 | 1.84 m | 22.8% | -22.8% | 0.2% | 1.3% | 0.0% |
| prior_horizon | 10-20 m | 3631 | 2.89 m | 19.8% | -19.7% | 5.1% | 11.6% | 0.0% |
| prior_horizon | 20-40 m | 7119 | 4.33 m | 15.7% | -12.5% | 17.5% | 33.6% | 0.0% |
| prior_horizon | 40+ m | 2042 | 9.39 m | 20.3% | -0.1% | 22.6% | 46.6% | 1.2% |
| prior_selfcal | all | 13749 | 3.04 m | 14.0% | -13.3% | 12.0% | 26.5% | 0.0% |
| prior_selfcal | 0-10 m | 957 | 1.16 m | 14.6% | -14.6% | 3.2% | 10.6% | 0.0% |
| prior_selfcal | 10-20 m | 3631 | 1.97 m | 13.8% | -13.7% | 7.3% | 18.4% | 0.0% |
| prior_selfcal | 20-40 m | 7119 | 3.77 m | 13.4% | -12.5% | 14.0% | 29.9% | 0.0% |
| prior_selfcal | 40+ m | 2042 | 7.80 m | 16.8% | -14.1% | 17.7% | 36.4% | 0.2% |
| truefov_horizon | all | 13749 | 2.22 m | 10.9% | -1.8% | 25.0% | 47.7% | 0.2% |
| truefov_horizon | 0-10 m | 957 | 0.82 m | 10.3% | -10.3% | 19.4% | 36.3% | 0.0% |
| truefov_horizon | 10-20 m | 3631 | 1.27 m | 8.6% | -6.8% | 26.5% | 51.0% | 0.0% |
| truefov_horizon | 20-40 m | 7119 | 3.05 m | 10.9% | +1.7% | 27.1% | 49.6% | 0.0% |
| truefov_horizon | 40+ m | 2042 | 10.80 m | 23.1% | +16.0% | 17.7% | 40.4% | 1.2% |
| truefov_selfcal | all | 13749 | 1.56 m | 6.9% | +0.3% | 35.3% | 62.4% | 0.0% |
| truefov_selfcal | 0-10 m | 957 | 0.35 m | 4.4% | -0.9% | 46.7% | 74.0% | 0.0% |
| truefov_selfcal | 10-20 m | 3631 | 0.77 m | 5.2% | -0.0% | 41.5% | 71.1% | 0.0% |
| truefov_selfcal | 20-40 m | 7119 | 2.10 m | 7.4% | +1.0% | 32.3% | 59.0% | 0.0% |
| truefov_selfcal | 40+ m | 2042 | 5.49 m | 11.7% | -1.6% | 29.2% | 53.6% | 0.2% |

## Pedestrians

| Mode | Range bin | N | Median abs. error | Median AbsRel | Median bias | Within 1 sigma | Within 2 sigma | No range |
|---|---|---|---|---|---|---|---|---|
| oracle | all | 2810 | 1.36 m | 9.4% | +7.1% | 24.0% | 50.4% | 0.0% |
| oracle | 0-10 m | 786 | 0.56 m | 7.4% | +7.3% | 23.9% | 68.4% | 0.0% |
| oracle | 10-20 m | 1092 | 1.61 m | 10.5% | +8.9% | 25.6% | 46.7% | 0.0% |
| oracle | 20-40 m | 843 | 2.89 m | 11.6% | +3.5% | 23.4% | 40.9% | 0.0% |
| oracle | 40+ m | 89 | 10.62 m | 24.7% | +13.9% | 11.2% | 27.0% | 0.0% |
| level | all | 2810 | 1.74 m | 13.8% | +12.9% | 17.5% | 35.2% | 0.0% |
| level | 0-10 m | 786 | 0.94 m | 12.2% | +12.2% | 11.7% | 36.6% | 0.0% |
| level | 10-20 m | 1092 | 2.33 m | 16.0% | +15.8% | 17.6% | 32.7% | 0.0% |
| level | 20-40 m | 843 | 3.93 m | 14.5% | +11.3% | 22.2% | 36.5% | 0.0% |
| level | 40+ m | 89 | 6.56 m | 14.4% | +5.0% | 22.5% | 39.3% | 0.0% |
| prior | all | 2810 | 1.64 m | 15.9% | -8.6% | 18.5% | 34.4% | 0.0% |
| prior | 0-10 m | 786 | 1.35 m | 17.5% | -17.5% | 4.8% | 10.2% | 0.0% |
| prior | 10-20 m | 1092 | 1.71 m | 12.2% | -6.9% | 25.5% | 45.7% | 0.0% |
| prior | 20-40 m | 843 | 4.10 m | 16.8% | +8.0% | 23.4% | 43.3% | 0.0% |
| prior | 40+ m | 89 | 27.80 m | 59.9% | +59.9% | 7.9% | 24.7% | 0.0% |
| prior_horizon | all | 2810 | 2.50 m | 20.0% | -17.1% | 10.5% | 20.6% | 0.0% |
| prior_horizon | 0-10 m | 786 | 1.43 m | 18.6% | -18.6% | 3.6% | 7.4% | 0.0% |
| prior_horizon | 10-20 m | 1092 | 2.80 m | 20.5% | -17.1% | 12.1% | 22.8% | 0.0% |
| prior_horizon | 20-40 m | 843 | 5.66 m | 21.4% | -9.6% | 14.8% | 29.5% | 0.0% |
| prior_horizon | 40+ m | 89 | 21.64 m | 45.8% | +16.7% | 11.2% | 25.8% | 0.0% |
| prior_selfcal | all | 2810 | 2.12 m | 17.5% | -14.8% | 11.1% | 23.4% | 0.0% |
| prior_selfcal | 0-10 m | 786 | 1.32 m | 17.0% | -17.0% | 4.6% | 10.9% | 0.0% |
| prior_selfcal | 10-20 m | 1092 | 2.43 m | 18.0% | -14.5% | 10.6% | 22.6% | 0.0% |
| prior_selfcal | 20-40 m | 843 | 4.55 m | 17.1% | -8.2% | 16.6% | 35.1% | 0.0% |
| prior_selfcal | 40+ m | 89 | 13.60 m | 28.6% | -4.3% | 21.3% | 32.6% | 0.0% |
| truefov_horizon | all | 2810 | 1.61 m | 12.1% | -4.0% | 21.5% | 42.7% | 0.0% |
| truefov_horizon | 0-10 m | 786 | 0.50 m | 6.9% | -6.0% | 34.2% | 61.7% | 0.0% |
| truefov_horizon | 10-20 m | 1092 | 1.72 m | 12.7% | -3.9% | 19.4% | 40.0% | 0.0% |
| truefov_horizon | 20-40 m | 843 | 4.43 m | 17.9% | +5.1% | 14.0% | 31.7% | 0.0% |
| truefov_horizon | 40+ m | 89 | 20.53 m | 44.8% | +35.6% | 5.6% | 13.5% | 0.0% |
| truefov_selfcal | all | 2810 | 1.28 m | 9.3% | -1.5% | 27.1% | 53.2% | 0.0% |
| truefov_selfcal | 0-10 m | 786 | 0.41 m | 5.3% | -4.0% | 44.0% | 75.3% | 0.0% |
| truefov_selfcal | 10-20 m | 1092 | 1.33 m | 9.6% | -1.1% | 25.4% | 51.3% | 0.0% |
| truefov_selfcal | 20-40 m | 843 | 4.03 m | 15.4% | +6.1% | 16.0% | 37.8% | 0.0% |
| truefov_selfcal | 40+ m | 89 | 14.58 m | 31.7% | +9.6% | 4.5% | 27.0% | 0.0% |
