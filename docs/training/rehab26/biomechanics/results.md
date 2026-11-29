# 스쿼트·푸시업 정상 기준 점수 개선

스쿼트 최고 AUROC는 0.804, 바닥 푸시업 최고 AUROC는 0.721이었다. 직전 최고 후보인 정상 반복 5개 비교는 같은 평가셋에서 각각 0.553, 0.646이었다. 수치는 반복을 분할한 뒤 각 반복을 독립적으로 채점한 Python 실험 결과다.

## 주요 결과

각 큐 발동률은 정상 반복 또는 오류 반복 중 주어진 후보의 정상 보정 임계값을 넘은 비율이다. 소수점은 표에서 반올림했다.

| 운동과 방식 | AUROC | 정상 큐 | 오류 큐 |
|---|---:|---:|---:|
| 스쿼트 · 직전 후보 | 0.553 | 17.9% | 15.5% |
| 스쿼트 · 참가자 교차 보정 및 시점별 기준 | **0.804** | **2.2%** | **37.2%** |
| 스쿼트 · 관절간 관계 및 시점별 기준 | 0.766 | 6.0% | 40.4% |
| 바닥 푸시업 · 직전 후보 | 0.646 | 9.2% | 8.9% |
| 바닥 푸시업 · 구간별 기하 측정 | 0.716 | 12.3% | 24.4% |
| 바닥 푸시업 · 구간별 기하 측정과 DTW 결합 | **0.721** | 0.8% | 3.3% |
| 바닥 푸시업 · 구간별 기하 측정과 DTW 결합, 시점별 기준 | 0.720 | 1.5% | 7.8% |

스쿼트 최고 후보의 시점별 AUROC는 정면 0.792, 대각선 0.837, 측면 0.770이었다. 동일한 554회 반복에서 세 카메라의 예측을 평균하면 0.877이었다. 뒤꿈치가 들린 오류의 큐 발동률은 82.1%였고 깊이 부족은 10.1%였다. 기록된 오류 유형을 맞힌 비율은 top-1 50.2%, top-2 70.4%였다. 하나의 규칙이 여러 관절을 가리키므로 부위 겹침 지표는 단일 관절 정확도와 별도로 남겼다.

푸시업 기하 측정 단독 방식은 클립 라벨이 있는 26개 영상에 대해 반복 점수를 평균했을 때 AUROC 0.716이었다. DTW 결합 방식의 반복 점수는 측면 0.774, 대각선 0.677, 정면 0.286이었다. 정면 표본은 17회이고 오류 표본은 3회였다. 결합 방식에서 고정 기준으로 실제 큐가 뜨는 비율이 낮아, 영상별 변동과 큐 기준의 검증이 더 필요하다.

## 다섯 실험

| 라운드 | 변경 | 확인 결과 |
|---|---|---|
| 1 | 위험 방향을 지정한 기하 특징. 깊이, 무릎 간격과 전진, 몸통 측면 기울기, 뒤꿈치 들림, 팔·엉덩이 가동범위 | 2D 시점별 기준과 뒤꿈치·발끝 추가로 스쿼트 0.730, 바닥 푸시업 0.702 |
| 2 | 공개 MediaPipe 월드 키포인트로 3차원 기하를 계산하고 2D 점수와 결합 | 스쿼트 0.757 |
| 3 | 정상 참가자를 번갈아 제외해 교차 보정하고, 전체 또는 자동 시점별 임계값 적용 | 스쿼트 0.804. 바닥 푸시업에서 같은 보정의 큐 발동률은 낮았음 |
| 4 | 바닥 한 구간과 함께 움직임 중 지속된 잔차를 측정하고 기존 DTW와 결합 | 바닥 푸시업 0.721 |
| 5 | 정상 특징의 공분산으로 관절간 관계를 보정하고 시점별 임계값 적용 | 스쿼트 0.766, 오류 큐 40.4% |

## 검증 조건

- REHAB26 스쿼트는 정상 276회, 오류 278회다. 같은 반복을 찍은 세 카메라 1,662건을 사용했고 한 사람의 모든 시점은 같은 폴드에 배정했다. 외부 테스트 참가자는 각 폴드의 학습, 시점 추정기 적합, 임계값 산출에서 제외했다. 교차 보정은 외부 테스트 참가자를 제외한 네 명 중 매번 세 명의 정상 반복으로 적합하고 다음 한 명의 정상 반복으로 보정했다. 홀드아웃 추정값은 네 모델 점수의 중앙값이다.
- 바닥 푸시업은 Mendeley v3의 기존 참가자 홀드아웃 5명과 정상 130회, 오류 90회를 사용했다. 원본 클립의 정상·오류 라벨이 반복에 상속된다. 전체 테스트셋을 반복해서 본 탐색적 비교이므로 참가자와 클립을 추가한 별도의 검증이 필요하다.
- 임계값은 정상 보정 점수의 95백분위수로 정했다. 시점별 기준은 정상 관측 32건, 두 참가자 이상이 있는 시점에 한해 전체 기준과 통합했다. 오류 자세 라벨은 지표 산출에 사용했다. JSON 안의 10% 정상 큐 기준 검출률은 테스트 ROC 곡선에서 읽은 비교용 지표이며 실제 임계값의 큐 발동률과 구별한다.
- MM-Fit 홀드아웃 세트 30개에서 카운팅 MAE를 다시 계산해 0.0667회였다. 단위 테스트 26개를 통과했다. 깊이가 얕아질 때 위험 방향 점수가 커지는지 스쿼트와 푸시업 모두 합성 반복으로 검증했다. 온디바이스 지연은 이번 실험에서 측정하지 않았다.

## 외부 스쿼트 비교

REHAB26의 첫 번째 폴드에서 모델과 임계값을 적합하고 Mendeley 스쿼트 362회와 REHAB24 스쿼트 46회에 적용했다. 이전 키포인트 캐시는 발끝·뒤꿈치를 제공하지 않아 발목 기반 특징만 썼다. REHAB24 오류 표본은 10회였고 REHAB26과 참가자가 중복됐는지는 확인되지 않았다. EC3D의 91회는 규칙이 가리키는 관절 묶음과 주석 부위가 겹치는지 평가했다. 단일 관절이나 오류 방향의 정확도를 뜻하지 않는다.

| 후보 | Mendeley 362회 AUROC / 정상 큐 / 오류 큐 | REHAB24 46회 AUROC / 정상 큐 / 오류 큐 |
|---|---:|---:|
| 직전 정상 반복 5개 비교 | 0.600 / 61.4% / 66.9% | 0.892 / 41.7% / 100% |
| 교차 보정 및 시점별 기준 | 0.716 / 24.5% / 55.1% | 0.567 / 22.2% / 10.0% |
| 관절간 관계 및 시점별 기준 | 0.635 / 54.3% / 72.5% | 0.972 / 27.8% / 100% |

EC3D에서 관절 부위 겹침 비율은 관절간 관계 후보의 top-1 25.3%, top-2 73.6%였다. 주 평가셋 최고 후보는 Mendeley에서 이전 후보보다 AUROC가 높고 정상 큐는 적었지만, REHAB24에서는 반대로 AUROC와 오류 검출률이 낮았다.

## 출처와 재현

- [REHAB26-ViewAngles](https://zenodo.org/records/23018128), CC BY-NC 4.0. 공식 MediaPipe 포즈의 Ex6 2D 뒤꿈치·발끝 및 3D 좌표를 활용했다. 파일 무결성은 레코드의 MD5와 대조했다.
- [Mendeley 운동 영상 v3](https://data.mendeley.com/datasets/kgbb3yn47p/3), CC BY 4.0. 기존 MediaPipe 포즈 캐시를 사용했다.
- [REHAB24-6](https://zenodo.org/records/13305826), CC BY-NC 4.0. [EC3D](https://github.com/Jacoo-Zhao/3D-Pose-Based-Feedback-For-Physical-Exercises)는 외부 평가에만 사용했고 원본과 포즈 캐시는 서버 데이터 디렉터리에 보관했다.

RunPod 저장소에서 실행한다. 첫 실행에서 REHAB26의 공식 포즈 ZIP이 필요하면 `/workspace/training/runs/biomechanics-v4/official-pose.zip`에 받아 MD5 `303ba8e1c236ee52dac7c0b8ac23789f`를 대조한다. 다음 실행에서는 생성한 키포인트 캐시를 재사용한다. 구간 DTW 실험은 기존 REHAB26 폴드별 정상 템플릿이 필요하다.

```sh
export PYTHONPATH="$PWD/ai/sigmate-ai-demo/src"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=/workspace/training/tmp XDG_CACHE_HOME=/workspace/training/cache
py=/workspace/training/.venv/bin/python
"$py" -m sigmate_ai.deviation.biomechanics_trial --exercise squat --official-feet --external
"$py" -m sigmate_ai.deviation.biomechanics_trial --exercise push_up
"$py" -m sigmate_ai.deviation.biomechanics_world_trial
"$py" -m sigmate_ai.deviation.biomechanics_calibration --exercise squat --external
"$py" -m sigmate_ai.deviation.biomechanics_calibration --exercise push_up
"$py" -m sigmate_ai.deviation.biomechanics_phase_trial --exercise squat
"$py" -m sigmate_ai.deviation.biomechanics_phase_trial --exercise push_up
"$py" -m sigmate_ai.deviation.biomechanics_covariance_trial --exercise squat --external
"$py" -m sigmate_ai.deviation.biomechanics_covariance_trial --exercise push_up
```
