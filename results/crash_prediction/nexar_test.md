# Real crashes and near-misses: the Nexar test clips

Generated 2026-12-22 22:18 UTC by `scripts/evaluate_nexar.py`. 1344 clips of about 10 s from 568 videos. Half end 0.5, 1 or 1.5 s before a collision or a close call, half are normal driving. The model was chosen and trained on the training videos; these clips were scored once.

## Average precision

| | Mean | 95% interval | 0.5 s before | 1 s | 1.5 s | Public half | Private half | All clips together |
|---|---|---|---|---|---|---|---|---|
| The collision warning (highest 1/TTC in the last second) | **0.643** | 0.599 to 0.683 | 0.663 | 0.637 | 0.629 | 0.651 | 0.636 | 0.645 |
| Height of the tallest vehicle | **0.702** | 0.661 to 0.754 | 0.744 | 0.688 | 0.674 | 0.725 | 0.689 | 0.704 |
| Crash-risk model | **0.851** | 0.815 to 0.885 | 0.879 | 0.846 | 0.828 | 0.842 | 0.863 | 0.854 |

## Events caught

Thresholds are from the training videos.

| | Normal clips set off | Events caught 0.5 s before | 1 s | 1.5 s |
|---|---|---|---|---|
| The warning, on in the last 3 s | 22% | 49% | 43% | 39% |
| Crash risk, as often as the warning | 21% | 87% | 76% | 66% |
| Crash risk, one normal clip in ten | 12% | 74% | 59% | 45% |
| Crash risk, one normal clip in twenty | 6% | 61% | 39% | 28% |

The warning came on 161 times an hour in the normal clips (46 min). These were recorded because the car braked hard or sped up suddenly, so they are not ordinary driving.
