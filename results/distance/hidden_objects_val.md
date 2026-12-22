# Objects hidden behind other road users: Cityscapes val

Generated 2026-12-22 15:50 UTC by `scripts/study_hidden_objects.py`, 500 images.

## Vehicles whose whole lower edge lies on nearer boxes

D-FINE boxes matched to the 3D labels at any occlusion, true field of view, self-calibrated per city. Boxes already set aside (cut by the image, ending on a wall, pole, person...) are not counted.

| Box | Vehicles | Median distance error | Bias | Error > 50% |
|---|---|---|---|---|
| lower edge covered | 38 (1.6%) | 29.2% | +22.6% | 32% |
| rest | 2272 (98.4%) | 14.0% | +1.7% | 11% |

## People

1704 detected people; the feet of 13.7% end on another object in the pixel labels. The rule flags 4.2%, and is right for 67% of those. The segmentation test (a wall, person or bicycle under the box) alone finds 56% of the hidden feet, both together 72%.
