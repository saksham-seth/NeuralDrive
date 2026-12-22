# Crash risk: choosing the model on the training videos

Generated 2026-12-22 19:31 UTC by `scripts/train_crash_risk.py`. 1500 Nexar training videos, half ending in a collision or a close call, cut into 3292 clips as the challenge cuts its test set. Average precision, five-fold cross-validation over whole videos; the first two rows need no training.

| | Mean AP | 0.5 s before | 1 s | 1.5 s |
|---|---|---|---|---|
| the warning as it is | 0.623 | 0.652 | 0.615 | 0.601 |
| height of the tallest vehicle | 0.716 | 0.731 | 0.718 | 0.698 |
| logistic regression | 0.812 | 0.840 | 0.816 | 0.780 |
| random forest | 0.846 | 0.868 | 0.854 | 0.815 |
| boosted trees, depth 2, 120 trees | 0.840 | 0.862 | 0.850 | 0.806 |
| boosted trees, depth 2, 250 trees | 0.843 | 0.866 | 0.852 | 0.811 |
| boosted trees, depth 2, 400 trees | 0.843 | 0.868 | 0.853 | 0.808 |
| boosted trees, depth 3, 120 trees | 0.844 | 0.869 | 0.854 | 0.809 |
| **boosted trees, depth 3, 250 trees** | **0.847** | 0.872 | 0.857 | 0.812 |
| boosted trees, depth 3, 400 trees | 0.844 | 0.871 | 0.856 | 0.806 |
| boosted trees, depth 4, 120 trees | 0.844 | 0.872 | 0.856 | 0.804 |
| boosted trees, depth 4, 250 trees | 0.845 | 0.875 | 0.857 | 0.804 |
| boosted trees, depth 4, 400 trees | 0.845 | 0.874 | 0.857 | 0.804 |

Chosen: boosted trees, depth 3, 250 trees (95% interval of its mean AP 0.82 to 0.87, over videos).

## Events caught

| | Normal clips set off | 0.5 s before | 1 s | 1.5 s |
|---|---|---|---|---|
| The warning, on in the last 3 s | 19% | 44% | 40% | 35% |
| Crash risk, as often as the warning | 19% | 77% | 75% | 69% |
| Crash risk, one normal clip in ten | 10% | 64% | 59% | 50% |
| Crash risk, one normal clip in twenty | 5% | 53% | 46% | 31% |

Most used measurements: course_gain 10%, height_0 8%, width_0 7%, tallest_now 6%, middle_gain 5%, side 5%, bottom_0 4%, inward_0 3%, height_gain 3%, drift_0 3%, width_gain 3%, road_now 3%.
