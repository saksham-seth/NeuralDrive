# Hidden ground contact from segmentation: Cityscapes 3D val

Generated 2026-12-22 15:50 UTC by `scripts/study_contact_occlusion.py`. 500 images; D-FINE boxes matched to the labels, true FOV, self-calibrated per city, contact offset. Error = (range - nearest-corner distance) / distance; + = too far.

| Label under the box | Vehicles | Median abs. error | Median error | Error > 25% |
|---|---|---|---|---|
| occluder class (wall, fence, pole, vegetation, person, rider, bicycle) | 30 (2.4%) | 25.4% | +16.9% | 53.3% |
| anything else | 1207 (97.6%) | 10.9% | +3.2% | 19.2% |

By the most common label under the box (n >= 10):

| Label | Vehicles | Median abs. error | Median error | Error > 25% |
|---|---|---|---|---|
| road | 914 (73.9%) | 10.5% | +2.8% | 17.3% |
| sidewalk | 98 (7.9%) | 13.2% | +2.3% | 24.5% |
| terrain | 30 (2.4%) | 14.9% | +11.9% | 26.7% |
| car | 158 (12.8%) | 10.4% | +5.0% | 23.4% |
| bicycle | 13 (1.1%) | 31.3% | +31.3% | 61.5% |
