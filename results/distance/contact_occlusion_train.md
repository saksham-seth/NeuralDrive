# Hidden ground contact from segmentation: Cityscapes 3D train

Generated 2026-12-22 15:54 UTC by `scripts/study_contact_occlusion.py`. 2975 images; D-FINE boxes matched to the labels, true FOV, self-calibrated per city, contact offset. Error = (range - nearest-corner distance) / distance; + = too far.

| Label under the box | Vehicles | Median abs. error | Median error | Error > 25% |
|---|---|---|---|---|
| occluder class (wall, fence, pole, vegetation, person, rider, bicycle) | 161 (2.3%) | 25.7% | +21.5% | 51.6% |
| anything else | 6957 (97.7%) | 11.2% | +4.7% | 20.8% |

By the most common label under the box (n >= 10):

| Label | Vehicles | Median abs. error | Median error | Error > 25% |
|---|---|---|---|---|
| road | 5061 (71.1%) | 10.6% | +3.1% | 19.1% |
| sidewalk | 669 (9.4%) | 13.3% | +7.5% | 24.1% |
| pole | 18 (0.3%) | 31.4% | +31.4% | 50.0% |
| vegetation | 48 (0.7%) | 23.4% | +15.0% | 45.8% |
| terrain | 200 (2.8%) | 15.7% | +13.1% | 33.0% |
| person | 42 (0.6%) | 24.7% | +20.6% | 50.0% |
| car | 995 (14.0%) | 12.3% | +8.9% | 24.2% |
| bicycle | 39 (0.5%) | 28.9% | +28.4% | 53.8% |
