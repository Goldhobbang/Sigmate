# MM-Fit improvement rounds

Selection uses validation subject 8 only. Test participants 2, 3, 4, 9 are held out.
Each round changes one setting from the preceding round; max 5 rounds / 6 hours.
No expert quality labels: candidate-normal distributions and geometric synthetic bad only.

| Round | Change | Validation count MAE | Exact sets | Synthetic macro F1 |
|---|---|---:|---:|---:|
| 1 | Fixed-angle baseline (configured gates, no MediaPipe visibility gate) | 7.500 | 0.000 | 0.646 |
| 2 | Counter only: adaptive hysteresis replaces fixed gates | 0.000 | 1.000 | 0.646 |
| 3 | Counter only: minimum observed range 18 -> 12 degrees | 0.000 | 1.000 | 0.646 |
| 4 | Normal envelope only: k 3.0 -> 2.5 | 0.000 | 1.000 | 0.626 |
| 5 | Template aggregation only: aligned mean -> median | 0.000 | 1.000 | 0.610 |

Selected round: 2.

Final held-out test metrics: see test-metrics.json.
Synthetic F1/localization is not real-user form accuracy. 2D viewpoint/occlusion limits remain.
Good repetitions are not certified: the dataset has no form-quality labels.
