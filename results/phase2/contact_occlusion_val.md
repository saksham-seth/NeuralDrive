# Hidden ground contact from segmentation: Cityscapes 3D val

Generated 2026-12-21 19:39 UTC by `scripts/study_contact_occlusion.py`. 500 images; D-FINE boxes matched to the labels, true FOV, self-calibrated per city, contact offset. Error = (range - nearest-corner distance) / distance; + = too far.

| Label under the box | Vehicles | Median abs. error | Median error | Error > 25% |
|---|---|---|---|---|
| occluder class (wall, fence, pole, vegetation, person, rider, bicycle) | 30 (2.4%) | 24.5% | +6.3% | 46.7% |
| anything else | 1206 (97.6%) | 11.3% | +2.9% | 18.7% |

By the most common label under the box (n >= 10):

| Label | Vehicles | Median abs. error | Median error | Error > 25% |
|---|---|---|---|---|
| road | 913 (73.9%) | 10.8% | +2.1% | 17.0% |
| sidewalk | 98 (7.9%) | 14.4% | +3.8% | 25.5% |
| terrain | 30 (2.4%) | 14.9% | +11.9% | 26.7% |
| car | 158 (12.8%) | 10.5% | +5.1% | 20.9% |
| bicycle | 13 (1.1%) | 25.3% | +25.3% | 53.8% |
