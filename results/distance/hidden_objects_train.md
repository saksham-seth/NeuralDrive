# Objects hidden behind other road users: Cityscapes train

Generated 2026-12-22 08:28 UTC by `scripts/study_hidden_objects.py`, 2975 images.

## Vehicles whose whole lower edge lies on nearer boxes

D-FINE boxes matched to the 3D labels at any occlusion, true field of view, self-calibrated per city. Boxes already set aside (cut by the image, ending on a wall, pole, person...) are not counted.

| Box | Vehicles | Median distance error | Bias | Error > 50% |
|---|---|---|---|---|
| lower edge covered | 243 (1.8%) | 33.9% | +22.9% | 37% |
| rest | 13159 (98.2%) | 14.6% | +2.7% | 11% |

## People

8449 detected people; the feet of 9.8% end on another object in the pixel labels. The rule flags 4.0%, and is right for 70% of those. The segmentation test (a wall, person or bicycle under the box) alone finds 47% of the hidden feet, both together 69%.
