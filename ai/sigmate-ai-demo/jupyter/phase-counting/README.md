# 스쿼트·푸시업 상태와 횟수 모델

스쿼트는 **sit / stand**, 푸시업은 **down / up**을 출력합니다. 관절각의 굽힌 구간과 편 구간을 학습하는 운동별 두 상태 모델과, 시간 순서대로 완성한 동작을 세는 카운터를 제공합니다. 기존 good/bad 품질 분류와 별개입니다.

| 운동 | 학습 모델 | 1회로 세는 순서 |
|---|---|---|
| 스쿼트 | `models/squat.json` | stand → sit → stand |
| 푸시업 | `models/push_up.json` | up → down → up |

처음부터 sit/down으로 시작하고 올라오기만 하면 1회로 세지 않습니다. 같은 자세를 유지하거나, 순간적으로 관절이 튀거나, 긴 검출 끊김 전후의 상태가 바뀌는 것만으로 횟수가 증가하지 않습니다. 프레임별 상태가 불확실할 때는 마지막 확정 상태를 유지하고 카운팅을 보류합니다. 초기화하거나 긴 검출 누락 후에는 `unknown`일 수 있습니다.

상태 확정에는 신뢰할 수 있는 관측을 두 번 이상 요구합니다. 0.2초 이내의 짧은 누락은 직전 확정 후보를 보존하지만, 누락 프레임 자체를 상태의 증거로 세지 않습니다. 사람의 연속성은 어깨·골반 위치로 확인해 정상적인 스쿼트의 상하 이동을 운동자 교체로 취급하지 않습니다.

2026-11-28 개선판 **1.1.0**은 빠른 반복의 누락을 줄입니다. 기본 영상 분석을 초당 최대 15회로 늘리고, 마지막으로 높은 관절각을 본 시각과 stand/up 상태에 복귀한 시각을 구분했습니다. 최소 반복 간격은 확정한 stand/up 전환 사이에서 확인하고, 오래 멈춘 굽힘 동작은 별도의 최대 활동 시간으로 제한합니다. 학습된 GMM 가중치는 그대로이며 이번 개선은 관절 샘플링과 횟수 처리에 적용했습니다. [비교 결과](evaluation/RESULTS.md)에 개선되지 않은 영상도 함께 기록했습니다.

## 주피터에서 실행

1. 이 폴더의 `Sigmate_Phase_Counting.ipynb`를 엽니다.
2. 새 환경이면 설치 셀의 주석을 해제해 `%pip install -r requirements.txt`를 실행하고 커널을 재시작합니다. 이미 패키지가 있는 검증 환경에서는 바로 전체 셀을 실행합니다.
3. 운동을 선택하고 영상을 업로드하거나 서버의 영상 경로를 입력합니다.
4. 측면 촬영과 전신 확인 후 **상태와 횟수 분석**을 누릅니다.

영상에 각 시각의 상태와 누적 횟수를 표시합니다. 결과 JSON에는 상태, 관절각, 분류 점수, 1회 완료 시각이 들어갑니다. 새 영상마다 카운터를 초기화하며, 원본 영상은 변경하지 않습니다. `uploads/`와 `outputs/`는 로컬 작업 파일로 Git에서 제외합니다. 브라우저에서 결과 MP4를 재생하려면 H.264 인코더가 있는 `ffmpeg`를 PATH에 두세요. 없으면 다운로드 가능한 MPEG-4 결과 파일을 생성합니다.

서비스 결과에는 `counter_version`, `extraction_pipeline`, `sample_fps`도 포함합니다. 완료 이벤트의 `start_seconds`는 마지막 stand/up 관측 시각이며, 최소 간격에 사용하는 `transition_period_seconds`와 구분됩니다. 기존 v2 관절 파일도 명시적으로 읽을 수 있지만 초당 10회로 추출한 파일을 재사용하면 새 프레임 관측은 추가되지 않습니다. 개선된 샘플링을 적용하려면 원본 영상을 다시 분석하세요. 서비스에서 관절을 직접 전달할 때도 가능하면 초당 15회 이상 전달하세요.

## 학습한 내용과 제한

현재 데이터의 good/bad는 영상 전체 품질 라벨이며 프레임별 sit/stand/down/up 라벨이 아닙니다. 이를 상태 정답으로 복사하지 않았습니다. 학습 참가자의 측면 영상에서 관측한 관절각에 두 성분 Gaussian mixture를 비지도 학습했습니다. 낮은 각도의 성분을 sit/down, 높은 각도의 성분을 stand/up으로 연결했습니다. 공유 분산을 사용해 관절각이 커질수록 stand/up 점수가 단조 증가하게 했습니다. 모델의 평균·분산·혼합 비중은 실제 데이터에서 학습한 값입니다. 추론은 NumPy만 사용하며 Torch나 scikit-learn이 필요하지 않습니다.

참가자 단위로 분리하고, 다른 참가자 번호에 같은 바이트의 영상이 있으면 두 번호를 연결해 같은 분할에 둡니다. 학습 분할에서만 모델을 맞추며 참가자 그룹마다 같은 수의 표본을 사용합니다. 신호의 지속 시간·누락 처리 등 카운터의 운영값은 별도 설정이며 학습 가중치라고 표현하지 않습니다. `evaluation/split_protocol.json`, `training_report.json`, `data_manifest.json`에 근거를 기록합니다.

프레임별 상태와 반복 횟수의 독립적인 전문가 정답은 없습니다. 따라서 상태·카운팅 정확도를 임의의 수치로 표시하지 않습니다. `evaluation/visual_review_reference.json`은 일부 영상을 일정 간격으로 본 보조 검토 기록이며, 전문가가 확인한 독립적인 정답이 아닙니다. 마지막 동작이 불명확한 영상에는 횟수 범위를 기록합니다. 이 검토 표본은 모델 가중치를 학습하는 데 사용하지 않습니다.

초기 표본 검토에서 상하 이동을 운동자 교체로 잘못 처리하는 문제를 찾아 연속성과 짧은 누락 처리를 수정했습니다. `initial_*` 기록은 수정 전 결과이며, 최종 검토 표본은 이 수정에 참고했으므로 독립적인 테스트 집합으로 해석하지 않습니다. 학습 파라미터는 계속 학습 참가자의 관절 데이터에서만 추정했습니다.

**지원 범위는 측면에서 한 사람의 전신이 보이는 영상입니다.** 얕은 동작이 학습한 굽힘 상태까지 도달하지 않거나, 가림·모션 블러·잘못 선택한 운동자로 관절을 얻지 못하면 누락될 수 있습니다. 이 모델은 자세의 올바름이나 특정 관절의 오류를 판정하지 않습니다. 정면·대각선 성능은 검증하지 않았습니다. MediaPipe 0.10.14, Python 3.11에서 관절을 추출했으며 다른 추출 버전의 동일 성능을 보장하지 않습니다.

## 서비스에서 프레임별 사용

서비스에서 이미 MediaPipe 관절을 얻고 있다면 영상 재추출 없이 아래처럼 사용합니다. 한 세션에 같은 운동자·카메라를 유지하고, 단조 증가하는 초 단위 타임스탬프를 전달합니다.

```python
from phase_runtime import PhaseSession

session = PhaseSession('squat')  # 또는 'push_up'
result = session.update(
    image=image_landmarks,       # (33, 3) normalized MediaPipe image coordinates
    visibility=visibility,      # (33,)
    presence=presence,          # (33,)
    timestamp_seconds=timestamp,
    aspect_ratio=width / height,
    detected=True,
    person_id='tracked_person_1',
)
print(result['state'], result['count'], result['counted'])
```

사람 ID가 바뀌면 세션의 횟수를 초기화합니다. `identity_changed=True`는 현재 횟수를 보존하면서 미완료 동작만 폐기합니다. 운동 종류·카메라·세션을 바꾸면 새 `PhaseSession`을 만들거나 `reset()`을 호출하세요. 현재 서비스의 Flutter·FastAPI·기존 웹캠 프로그램을 자동 변경하지 않습니다.

## 다시 학습하고 검사

`Sigmate_Phase_Training.ipynb`에서 원본 데이터 경로를 지정하고 학습 시작 버튼을 누릅니다. `squat/*/side/*.mp4`, `push_up/*/side/*.mp4` 구조를 읽으며 새 모델은 `retrained_models/`에 생성합니다. 기존 `models/`는 보존합니다. 학습에는 `requirements-train.txt`가 추가로 필요합니다.

카운터 동작 검사는 노트북 셀에서 실행할 수 있습니다.

```python
import subprocess, sys
subprocess.run([sys.executable, 'test_phase_counting.py'], check=True)
```

## 구현 참고

모델과 관절 추출 API는 [scikit-learn GaussianMixture 공식 문서](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html), [MediaPipe Pose Landmarker 공식 문서](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker?tab=Python)를 참고했습니다. 성능 설명의 근거는 이 폴더의 실제 학습·검증 기록입니다.
