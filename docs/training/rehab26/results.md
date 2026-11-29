# 무료 공개 데이터 기준 모델 학습 실험

결론: 학습·평가는 완료했지만 **실사용 교체를 권하지 않는다**. 실험 모델은 별도 JSON으로 저장했고, Python 기본 모델과 Flutter 에셋은 변경하지 않았다.

## 사용 데이터와 접근 범위

- REHAB26-ViewAngles Ex6 스쿼트: https://zenodo.org/records/23018128 , CC BY-NC 4.0. 관절 ZIP 686,028,292바이트를 받아 MD5 검증 후 Ex6 2D 항목 15개만 캐시하고 ZIP을 삭제했다. 8.4GB RGB 영상은 받지 않았다.
- 공식 MediaPipe Pose Full v0.10.20의 33관절 추정치에서 공유 17관절을 추출했다. 모션캡처 정답이나 새로 추출한 영상 포즈로 표시하지 않는다. 앱/기존 데이터의 추정기 차이가 있을 수 있다.
- 스쿼트 실제 반복 554개(정상 276 / 오류 278), 3개 동기화 카메라로 1662개 관측. 채택 1662, 추가 제외 0. 같은 동작의 카메라 관측을 독립 참가자로 세지 않는다.
- 라벨은 **1=correct, 5=incorrect**다. 오류 라벨과 additional_errors는 검증 및 충돌 확인에만 사용했다. 학습·임계값 보정에는 correct만 사용했다.
- 푸시업: 기존 Mendeley kgbb3yn47p v3의 공개 MediaPipe 캐시, CC BY 4.0. 바닥 푸시업 good 322개로 학습, 별도 참가자의 good 137개로 교정, 기존 홀드아웃 220개(정상 130 / 오류 90)로 평가했다.
- 사용자가 EgoExo-Fitness 승인 미취득을 확인했으며 무료 데이터만 쓰도록 지정했다. EgoExo-Fitness·Fit3D·FLAG3D의 가입·신청·다운로드·학습은 하지 않았다. MM-Fit과 EC3D는 기존 공개 캐시를 회귀 검증에만 재사용했다.

## 학습 및 평가 프로토콜

- 스쿼트 1개 고정 실험: 기존 mean/DTW 학습기를 유지하고 REHAB26 correct만으로 기준선을 새로 학습. 참가자 5명에서 train 2 / good calibration 2 / test 1로 순환하는 5-fold. 같은 사람의 모든 카메라·방향·반복은 하나의 역할에만 속한다.
- 각 fold의 all-view 학습은 사람·시점별 최대 20개, 총 120개 정상 관측을 고정 난수로 선택. 별도 시점 템플릿은 각각 40개. 교정은 두 참가자의 정상 관측 약 330개로 q95/q99를 산정한다.
- 스쿼트 데이터 추가 전의 baseline은 커밋 11ab4ad에 배포된 고정 모델이다. baseline과 이번 실험 모델을 동일 REHAB26 관측에서 비교한다. 이전 데이터셋의 사람과 REHAB26 사람의 실제 동일인 여부는 확인되지 않았으므로 baseline의 교차 데이터셋 독립성을 과장하지 않는다.
- 푸시업 1개 고정 실험: 기존 참가자 분할·표본 순서·cap·분산 바닥값·교정 정책은 보존하고 템플릿 집계를 mean에서 median으로만 변경했다. 시점 분류기는 새로 학습하지 않았다.
- 모든 모델·임계값의 해시를 먼저 고정한 뒤 incorrect/test를 채점했다. 오류 라벨로 모델이나 임계값을 조정하지 않았고, 결과를 보고 유리한 fold를 골라 배포하지 않았다.
- 저장한 실험 JSON의 스쿼트는 사전에 지정한 fold 1이며, 그 결과를 5-fold 평균 성능으로 오인하면 안 된다. 모든 fold 모델은 서버 runs/reference-v2에 남았다.

## 동일 평가셋의 전후 비교

오탐 수치는 **정상 반복의 deviation_score > 100 비율**이다. 실제 화면 큐 발생률과 구분한다.

| 운동 / 평가셋 | 기존 AUROC | 실험 AUROC | 기존 정상 점수>100 | 실험 정상 점수>100 |
|---|---:|---:|---:|---:|
| 스쿼트 / REHAB26 5-fold | 0.4314 | 0.4683 | 74.64% | 41.79% |
| 바닥 푸시업 / Mendeley 기존 test | 0.6369 | 0.6360 | 1.54% | 24.62% |

### 스쿼트 시점별 AUROC

| 원본 카메라 시점 | 관측 수 | 기존 | 실험 |
|---|---:|---:|---:|
| front | 554 | 0.4265 | 0.5165 |
| side | 303 | 0.4649 | 0.4880 |
| diagonal | 805 | 0.3456 | 0.4227 |

### 바닥 푸시업 시점별 AUROC

| 원본 카메라 시점 | 관측 수 | 기존 | 실험 |
|---|---:|---:|---:|
| front | 17 | 0.0000 | 0.5238 |
| side | 111 | 0.6908 | 0.6857 |
| diagonal | 92 | 0.6998 | 0.5866 |

푸시업 정면 test에는 오류가 3개뿐이다. 그 부분집합만 좋아진 결과를 전체 개선으로 해석하지 않는다. 스쿼트의 동일 반복 3개 카메라 점수를 평균한 554개 물리 반복 기준 AUROC도 기존 0.3567 / 실험 0.4489로 약하다.

## 관절 지적과 원인 진단

- REHAB26 정상 관측에서 관절 큐가 하나라도 발생한 비율: 기존 96.62% / 실험 88.41%. 이것은 만족스러운 정상 피드백 성능이 아니다.
- 고정 어깨폭 기반 시점 구분은 원본 카메라 시점 구간과 48.01%만 일치했다. 많은 관측이 다른 시점 기준과 비교될 수 있다. 이 진단으로 test 오류에 맞춘 추가 학습은 하지 않았다.
- 관절·구간별 q95를 여러 칸에 개별 적용하고 가장 큰 1~2개를 고르는 현재 규칙에는 다중 비교 문제가 있다. 전체 점수의 q95 교정이 개별 큐의 오탐률까지 통제하는 것은 아니다.
- 사람당 체형·ROM 차이, 2D 시점 투영, 서로 다른 포즈 추정기의 차이가 남는다. 위 진단을 모든 실패의 인과적 설명으로 확정하지 않는다.
- 오류 유형→관절 영역 매핑은 참고 지표다. 수동 관절 정답 정확도가 아니다. 뒤꿈치 들림은 공유17에 heel이 없어 발목 대리 영역으로만 평가했다.
- REHAB26 영역 top-1/top-2: 기존 21.94%/32.37%, 실험 25.06%/39.45%.
- 외부 EC3D 91개 오류 반복 영역 top-1/top-2: 기존 49.45%/60.44%, 실험 24.18%/40.66%로 회귀했다.

## 기존 코호트와 카운팅 회귀

| 기존 평가 코호트 | 기존 AUROC | 실험 AUROC |
|---|---:|---:|
| mendeley/squat | 0.5164 | 0.5291 |
| mendeley/push_up | 0.6369 | 0.6360 |
| rehab/squat | 0.6944 | 0.7750 |
| rehab/table_push_up | 0.8438 | 0.8438 |

위 기존 코호트 실험 수치는 사전 지정한 단일 fold 1 모델의 교차 데이터셋 결과다. REHAB24 스쿼트 AUROC가 올라가도 정상 점수>100 비율은 0%→19.44%로 악화했다. Mendeley 스쿼트의 정상 점수>100도 23.37%→55.43%로 악화했다. 따라서 AUROC 일부 상승만 근거로 모델을 교체하지 않는다.
- 기존 MM-Fit test 30세트 카운팅 MAE **0.066667**, 기존과 동일. 카운터와 min_range=12는 변경하지 않았다.
- 새 REHAB26의 165개 방향별 연속 세트(대략 세트당 10회, correct/incorrect 모두 포함) 카운팅 MAE 1.121212, 정확 일치 53.94%. 기존 MM-Fit과 다른 평가셋이므로 두 MAE를 직접 전후 개선으로 비교하지 않는다.
- Mendeley는 정답 반복 수가 없어 그 데이터의 카운팅 MAE를 만들지 않았다.

## 검증과 보존

- Python 22 tests passed. 사람 분리, 1/5 라벨 반전 방지, bad/다른 사람의 학습 제외를 검증했다.
- 데이터셋과 무관한 합성 입력 9개에서 기존 Dart 구현과 점수·DTW·관절·구간·방향·한글 문장이 일치했다(점수 허용오차 1e-5). 서버 Dart VM 평균 2.928ms, p95 3.687ms. 실기기 지연이 아니다.
- 실시간 코치 합성 입력 144프레임씩에서 스쿼트·푸시업 모두 기존/실험 3회 카운트와 deviation_score/joint_phase_feedback JSON 생성을 확인했다. RGB 새 촬영이나 실기기 테스트로 표시하지 않는다.
- 실험 모델: ai/sigmate-ai-demo/artifacts/deviation/reference-v2-experiment.json. 기본 normal-bundle.json과 Flutter 에셋은 SHA-256까지 동일하게 유지했다.
- 기록 시 작업 공간 7.310GB / 상한 15GB. 소요 18.0분 / 상한 360분. 원본 영상·캡처 포즈·NPZ·실제 포즈 픽스처는 커밋하지 않는다. 공개 테스트는 기존 손으로 정의한 합성 입력만 사용했다.
- 별도 데이터 기준선 1회와 푸시업 집계 방식 1회를 비교했다. five-fold는 스쿼트 실험의 검증 분할 수이며 추가 개선 라운드가 아니다. bad 결과에 맞춘 추가 튜닝은 중단했다.

## 실행 명령

최초 실행 시 logs/reference-v2/start.json이 없을 때만 6시간 시계를 생성한다. 같은 실행 중에는 이를 삭제·재설정하지 않는다. 모든 환경·데이터·캐시는 /workspace/training에 둔다.

```bash
cd /workspace/training/Sigmate
export PYTHONPATH=/workspace/training/Sigmate/ai/sigmate-ai-demo/src
export TMPDIR=/workspace/training/tmp XDG_CACHE_HOME=/workspace/training/cache XDG_CONFIG_HOME=/workspace/training/config MPLCONFIGDIR=/workspace/training/cache/matplotlib
/workspace/training/.venv/bin/python -m sigmate_ai.deviation.rehab26
/workspace/training/.venv/bin/python -m sigmate_ai.deviation.pushup_trial
/workspace/training/.venv/bin/python -m sigmate_ai.deviation.trial_regression
```

모델 수동 시연 시 webcam_demo.py의 --deviation-model에 실험 JSON을 지정할 수 있다. 기본 경로는 바꾸지 않는다.

## 라이선스

REHAB26-ViewAngles: Miriama Jánošová, Petra Budíková, Jan Sedmidubsky, DOI 10.5281/zenodo.23018128, CC BY-NC 4.0 / 비상업 연구용. Mendeley v3는 CC BY 4.0. 합쳐진 실험 JSON은 REHAB24/26 유래 정보가 있어 비상업 연구용으로 취급한다. 기존 EC3D 원본은 로컬 외부 검증에만 사용하며 재배포하지 않는다.
