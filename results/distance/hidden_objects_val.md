# Objects hidden behind other road users: Cityscapes val

Generated 2026-12-22 08:27 UTC by `scripts/study_hidden_objects.py`, 500 images.

## Vehicles whose whole lower edge lies on nearer boxes

D-FINE boxes matched to the 3D labels at any occlusion, true field of view, self-calibrated per city. Boxes already set aside (cut by the image, ending on a wall, pole, person...) are not counted.

| Box | Vehicles | Median distance error | Bias | Error > 50% |
|---|---|---|---|---|
| lower edge covered | 38 (1.6%) | 33.5% | +21.7% | 32% |
| rest | 2272 (98.4%) | 14.5% | +1.4% | 10% |

## People

1704 detected people; the feet of 13.7% end on another object in the pixel labels. The rule flags 4.2%, and is right for 67% of those. The segmentation test (a wall, person or bicycle under the box) alone finds 56% of the hidden feet, both together 72%.
