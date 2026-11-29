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

## Mendeley good/bad extension

Participant holdout and automatic-view validation F1 select the round. Original MM-Fit rounds above are retained.

| Round | One change | Validation known-view macro F1 | Auto-view macro F1 |
|---|---|---:|---:|
| 1 | Feature LogReg baseline | 0.6481 | 0.6455 |
| 2 | OOF suspected-label downweight only | 0.6248 | 0.6248 |
| 3 | Tiny 1D CNN instead of LogReg only | 0.6467 | 0.6452 |

Selected round: 1. Test mean auto-view F1: 0.5737.
OOF flags are suspicion, not corrected ground truth; original labels remain intact.
MM-Fit 3D projections are unlabelled consistency pairs, never assigned good/bad truth.


## Good-only deviation baseline (2026-11-29)
| Round | Change | Calibration policy | Frozen held-out results |
|---|---|---|---|
| 1 / A | Replace binary classifier with phase/joint good-only DTW normal envelopes; same JSON in Dart/Python | train good only; participant-disjoint good q95/q99 only | REHAB squat AUROC .6944, table push-up .8438; Mendeley squat .5164, push-up .6369; EC3D region proxy top1 .4945/top2 .6044; count MAE .066667 unchanged |

No B/autoencoder comparison; no further model/threshold changes made after seeing bad validation. Numerical missingness fixes are implementation repairs, not scientific tuning rounds. Weak Mendeley separation remains an explicitly reported limitation. See ../research.md.

## 2026-11-29: 무료 공개 데이터 후속 실험

| 실험 | 하나의 변화 | 동일 평가셋 AUROC | 정상 점수>100 | 결과 |
|---|---|---|---|---|
| 스쿼트 | REHAB26 correct-only 데이터 기준선, 5-person folds | .4314→.4683 | 74.64%→41.79% | 실사용 부적합 |
| 푸시업 | mean→median 템플릿 집계 | .6369→.6360 | 1.54%→24.62% | 회귀, 기본 모델 보존 |

잘 나온 fold 선택이나 bad/test로 임계값 재조정은 하지 않았다. [상세 결과](rehab26/results.md).

## 정상 기준 자세 점수 후속 개선

방향성 기하, MediaPipe 월드 좌표, 참가자 교차 보정, 구간 잔차와 DTW 결합, 정상 공분산의 다섯 실험을 진행했다. 같은 평가셋에서 최고 AUROC는 REHAB26 스쿼트 0.553에서 0.804, Mendeley 바닥 푸시업 0.646에서 0.721로 올랐다. 임계값과 재현 명령은 [스쿼트·푸시업 정상 기준 점수 개선](rehab26/biomechanics/results.md)에 있다.
