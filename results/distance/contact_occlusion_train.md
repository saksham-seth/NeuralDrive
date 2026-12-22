# Hidden ground contact from segmentation: Cityscapes 3D train

Generated 2026-12-21 19:58 UTC by `scripts/study_contact_occlusion.py`. 2975 images; D-FINE boxes matched to the labels, true FOV, self-calibrated per city, contact offset. Error = (range - nearest-corner distance) / distance; + = too far.

| Label under the box | Vehicles | Median abs. error | Median error | Error > 25% |
|---|---|---|---|---|
| occluder class (wall, fence, pole, vegetation, person, rider, bicycle) | 160 (2.2%) | 25.2% | +20.6% | 50.6% |
| anything else | 6954 (97.8%) | 11.2% | +4.4% | 20.8% |

By the most common label under the box (n >= 10):

| Label | Vehicles | Median abs. error | Median error | Error > 25% |
|---|---|---|---|---|
| road | 5059 (71.1%) | 10.5% | +2.8% | 18.9% |
| sidewalk | 668 (9.4%) | 13.2% | +7.6% | 25.4% |
| pole | 18 (0.3%) | 37.3% | +37.3% | 50.0% |
| vegetation | 48 (0.7%) | 22.8% | +15.0% | 45.8% |
| terrain | 200 (2.8%) | 15.3% | +11.4% | 33.5% |
| person | 41 (0.6%) | 24.0% | +19.7% | 48.8% |
| car | 995 (14.0%) | 12.7% | +9.4% | 24.4% |
| bicycle | 39 (0.5%) | 28.4% | +23.0% | 51.3% |
