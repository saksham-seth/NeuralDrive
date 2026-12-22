# The lens correction on cameras with a known lens

Generated 2026-12-22 17:23 UTC by `scripts/evaluate_lens.py`. A bend of -0.1 moves what is at the side of the picture by a tenth of half its width; a fisheye lens that sees 115 degrees has -0.36.

## Finding the bend

| Pictures | True bend | Drives or cities | Median error | Largest error | Bend reported |
|---|---|---|---|---|---|
| Cityscapes, as they are | 0 | 21 | 0.00 | 0.00 | 0 of 21 |
| Cityscapes, bent on purpose | -0.1 | 3 | 0.00 | 0.08 | 3 of 3 |
| Cityscapes, bent on purpose | -0.2 | 21 | 0.02 | 0.06 | 21 of 21 |
| Cityscapes, bent on purpose | -0.3 | 3 | 0.02 | 0.04 | 3 of 3 |
| KITTI originals, 6 a drive | -0.11 | 20 | 0.03 | 0.11 | 14 of 20 |

Sample clips (no truth): vid1.mp4 -0.02, vid2.mp4 -0.24, vid3.mp4 -0.38.

## Distances to vehicles within 40 m

Cityscapes val, 500 images, boxes from the detector. Median error (bias). Sides = the outer quarter of the picture's width on the left and on the right.

| Bend | Correction | Middle of the picture | Sides |
|---|---|---|---|
| 0.0 | none | 10% (+4%), n=694 | 10% (+3%), n=389 |
| 0.0 | bend found from the pictures | 10% (+4%), n=694 | 10% (+3%), n=389 |
| 0.0 | true bend | 10% (+4%), n=694 | 10% (+3%), n=389 |
| -0.1 | none | 9% (-4%), n=633 | 9% (-5%), n=452 |
| -0.1 | bend found from the pictures | 10% (+2%), n=633 | 9% (-1%), n=451 |
| -0.1 | true bend | 10% (+5%), n=633 | 9% (+2%), n=451 |
| -0.2 | none | 14% (-13%), n=580 | 13% (-11%), n=505 |
| -0.2 | bend found from the pictures | 10% (+2%), n=580 | 9% (+0%), n=504 |
| -0.2 | true bend | 11% (+5%), n=580 | 9% (+3%), n=504 |
| -0.3 | none | 22% (-21%), n=527 | 19% (-18%), n=558 |
| -0.3 | bend found from the pictures | 10% (+4%), n=527 | 9% (+1%), n=557 |
| -0.3 | true bend | 11% (+6%), n=527 | 9% (+3%), n=557 |
