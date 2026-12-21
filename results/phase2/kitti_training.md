# KITTI range evaluation (7481 training frames)

Camera: true height 1.65 m, true HFOV per set-up below; prior HFOV 90 deg and height 1.35 m. Objects: KITTI moderate, inside the pipeline's 2:1 centre crop (the middle 740 px of a 1224 px-wide frame).

Images not downloaded: image sizes come from the label boxes of each calibration group (1224x370 for 770 frames, 1242x375 for 6057 frames, 1239x374 for 358 frames, 1241x376 for 296 frames).

Camera set-ups (one per recording day). Cells: horizon row in the 256x512 model frame / camera height. Road plane: fitted to the set-up's vehicle 3D labels (what 'oracle' uses). Level: the principal point at the nominal 1.65 m (what 'level' uses). The other columns: the online estimate at the end of the run, one estimator per set-up, as the demo calibrates per video.

| Set-up (fx) | Image | True HFOV | Frames | Road plane (labels) | Level | prior_horizon | prior_selfcal | truefov_horizon | truefov_selfcal |
|---|---|---|---|---|---|---|---|---|---|
| 721.5 | 1242x375 | 81.4 deg | 6057 | 120.1 / 1.64 m (pitch +0.25 deg) | 118.0 / 1.65 m | 126.6 / 1.35 m | 121.2 / 1.62 m | 126.6 / 1.35 m | 121.2 / 1.62 m |
| 707.0 | 1224x370 | 81.8 deg | 770 | 116.8 / 1.71 m (pitch -0.94 deg) | 124.9 / 1.65 m | 121.7 / 1.35 m | 117.4 / 1.64 m | 121.7 / 1.35 m | 117.4 / 1.64 m |
| 718.3 | 1239x374 | 81.5 deg | 358 | 114.4 / 1.72 m (pitch -1.14 deg) | 124.2 / 1.65 m | 120.4 / 1.35 m | 112.8 / 1.82 m | 120.4 / 1.35 m | 112.8 / 1.82 m |
| 718.9 | 1241x376 | 81.6 deg | 296 | 120.2 / 1.67 m (pitch -0.69 deg) | 126.1 / 1.65 m | 125.9 / 1.35 m | 121.2 / 1.60 m | 125.9 / 1.35 m | 121.2 / 1.60 m |


## Vehicles

| Mode | Range bin | N | Median abs. error | Median AbsRel | Median bias | Within 1 sigma | Within 2 sigma | No range |
|---|---|---|---|---|---|---|---|---|
| oracle | all | 13749 | 1.74 m | 7.6% | +0.9% | 30.7% | 56.2% | 0.1% |
| oracle | 0-10 m | 957 | 0.39 m | 4.6% | +2.0% | 43.6% | 75.9% | 0.0% |
| oracle | 10-20 m | 3631 | 0.81 m | 5.6% | +1.3% | 37.8% | 66.4% | 0.0% |
| oracle | 20-40 m | 7119 | 2.40 m | 8.4% | +0.6% | 27.0% | 51.2% | 0.0% |
| oracle | 40+ m | 2042 | 6.47 m | 13.5% | -0.1% | 24.7% | 46.2% | 0.6% |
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
| prior_horizon | all | 13749 | 3.62 m | 18.6% | -15.9% | 13.1% | 27.3% | 0.3% |
| prior_horizon | 0-10 m | 957 | 1.92 m | 23.7% | -23.7% | 0.2% | 0.8% | 0.0% |
| prior_horizon | 10-20 m | 3631 | 2.96 m | 20.6% | -20.5% | 4.7% | 10.0% | 0.0% |
| prior_horizon | 20-40 m | 7119 | 4.32 m | 15.6% | -12.5% | 17.1% | 34.3% | 0.1% |
| prior_horizon | 40+ m | 2042 | 10.06 m | 21.5% | +3.4% | 20.0% | 46.7% | 2.1% |
| prior_selfcal | all | 13749 | 3.01 m | 14.2% | -12.9% | 13.8% | 27.8% | 0.1% |
| prior_selfcal | 0-10 m | 957 | 1.08 m | 13.3% | -13.3% | 6.3% | 19.2% | 0.0% |
| prior_selfcal | 10-20 m | 3631 | 1.95 m | 13.5% | -13.4% | 10.0% | 21.5% | 0.0% |
| prior_selfcal | 20-40 m | 7119 | 3.98 m | 14.4% | -12.7% | 14.9% | 29.6% | 0.0% |
| prior_selfcal | 40+ m | 2042 | 8.46 m | 18.2% | -11.1% | 20.6% | 36.8% | 0.6% |
| truefov_horizon | all | 13749 | 2.24 m | 11.1% | -2.3% | 23.9% | 46.0% | 0.3% |
| truefov_horizon | 0-10 m | 957 | 0.92 m | 11.4% | -11.4% | 13.1% | 29.3% | 0.0% |
| truefov_horizon | 10-20 m | 3631 | 1.32 m | 9.1% | -7.8% | 24.0% | 47.7% | 0.0% |
| truefov_horizon | 20-40 m | 7119 | 2.98 m | 10.7% | +1.7% | 27.3% | 50.4% | 0.1% |
| truefov_horizon | 40+ m | 2042 | 11.53 m | 25.2% | +20.2% | 16.7% | 34.9% | 2.1% |
| truefov_selfcal | all | 13749 | 1.78 m | 7.8% | +1.2% | 31.1% | 56.0% | 0.1% |
| truefov_selfcal | 0-10 m | 957 | 0.37 m | 4.5% | +0.6% | 45.0% | 75.9% | 0.0% |
| truefov_selfcal | 10-20 m | 3631 | 0.79 m | 5.4% | +0.6% | 39.4% | 66.4% | 0.0% |
| truefov_selfcal | 20-40 m | 7119 | 2.48 m | 8.8% | +1.4% | 27.6% | 51.2% | 0.0% |
| truefov_selfcal | 40+ m | 2042 | 6.86 m | 14.4% | +3.2% | 21.9% | 45.2% | 0.6% |

## Pedestrians

| Mode | Range bin | N | Median abs. error | Median AbsRel | Median bias | Within 1 sigma | Within 2 sigma | No range |
|---|---|---|---|---|---|---|---|---|
| oracle | all | 2810 | 1.20 m | 8.7% | +6.8% | 24.9% | 54.3% | 0.0% |
| oracle | 0-10 m | 786 | 0.55 m | 7.0% | +7.0% | 24.8% | 72.3% | 0.0% |
| oracle | 10-20 m | 1092 | 1.30 m | 8.8% | +7.0% | 30.3% | 53.0% | 0.0% |
| oracle | 20-40 m | 843 | 3.22 m | 11.8% | +5.8% | 19.3% | 42.3% | 0.0% |
| oracle | 40+ m | 89 | 9.25 m | 19.5% | +8.9% | 12.4% | 24.7% | 0.0% |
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
| prior_horizon | all | 2810 | 2.33 m | 20.8% | -18.7% | 10.3% | 21.5% | 0.0% |
| prior_horizon | 0-10 m | 786 | 1.75 m | 22.6% | -22.6% | 1.1% | 2.7% | 0.0% |
| prior_horizon | 10-20 m | 1092 | 2.58 m | 18.4% | -17.2% | 11.2% | 24.1% | 0.0% |
| prior_horizon | 20-40 m | 843 | 4.49 m | 16.9% | -10.4% | 17.3% | 35.6% | 0.0% |
| prior_horizon | 40+ m | 89 | 14.81 m | 31.1% | +20.3% | 13.5% | 21.3% | 0.0% |
| prior_selfcal | all | 2810 | 1.50 m | 12.2% | -10.3% | 16.9% | 34.5% | 0.0% |
| prior_selfcal | 0-10 m | 786 | 0.90 m | 11.6% | -11.5% | 11.6% | 25.3% | 0.0% |
| prior_selfcal | 10-20 m | 1092 | 1.63 m | 11.8% | -9.1% | 20.5% | 38.2% | 0.0% |
| prior_selfcal | 20-40 m | 843 | 3.64 m | 13.7% | -8.9% | 17.8% | 38.6% | 0.0% |
| prior_selfcal | 40+ m | 89 | 9.33 m | 19.6% | -5.3% | 10.1% | 32.6% | 0.0% |
| truefov_horizon | all | 2810 | 1.24 m | 11.1% | -5.7% | 21.2% | 41.5% | 0.0% |
| truefov_horizon | 0-10 m | 786 | 0.82 m | 10.7% | -10.6% | 12.6% | 30.9% | 0.0% |
| truefov_horizon | 10-20 m | 1092 | 1.32 m | 9.7% | -3.9% | 26.8% | 51.8% | 0.0% |
| truefov_horizon | 20-40 m | 843 | 3.90 m | 15.4% | +4.0% | 23.3% | 39.9% | 0.0% |
| truefov_horizon | 40+ m | 89 | 17.04 m | 39.8% | +39.8% | 9.0% | 24.7% | 0.0% |
| truefov_selfcal | all | 2810 | 1.12 m | 7.9% | +4.0% | 35.2% | 56.6% | 0.0% |
| truefov_selfcal | 0-10 m | 786 | 0.28 m | 3.6% | +2.3% | 58.1% | 78.1% | 0.0% |
| truefov_selfcal | 10-20 m | 1092 | 1.20 m | 8.2% | +5.4% | 33.2% | 54.8% | 0.0% |
| truefov_selfcal | 20-40 m | 843 | 3.27 m | 12.3% | +5.7% | 19.0% | 41.8% | 0.0% |
| truefov_selfcal | 40+ m | 89 | 10.58 m | 23.8% | +10.0% | 12.4% | 29.2% | 0.0% |
