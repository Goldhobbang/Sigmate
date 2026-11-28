# 저장된 모델과 주피터 노트북

전달용으로 보관한 푸시업·스쿼트 모델의 실제 가중치와 실행 파일을 모았습니다. 노트북은 해당 폴더에서 열어 실행합니다. 각 폴더는 기존 전달 ZIP의 파일을 보존하며, 새 업로드 영상과 추론 출력은 Git에서 제외합니다.

| 폴더 | 포함 모델 | 실행 노트북 |
|---|---|---|
| [phase-counting](phase-counting/) | 스쿼트 sit/stand, 푸시업 down/up 상태·횟수 모델 | `Sigmate_Phase_Counting.ipynb` |
| [improved-models](improved-models/) | 전체 촬영 방향 푸시업 v2, 개선 스쿼트 v3b | `Sigmate_Improved_Model.ipynb` |
| [repetition-analysis](repetition-analysis/README.ko.md) | 푸시업 측면 v1, 푸시업 반복 v2 실험 | `Sigmate_Pushup_Repetition_Model.ipynb` |
| [trained-models-v2](trained-models-v2/) | 이전 푸시업·스쿼트 v2 보관본 | `Sigmate_Model_Ready.ipynb` |

상태·횟수 모델은 개선판 1.1.0을 제공합니다. 학습 가중치를 보존하면서 빠른 반복 누락 처리와 영상 분석 간격을 수정했습니다. [영상별 개선 전후 결과](phase-counting/evaluation/RESULTS.md)에 남은 누락과 검증 범위를 함께 기록했습니다.

실제 모델 파일은 다음과 같습니다.

- `improved-models/sigmate_models_improved_v1/push_up.torchscript.pt`
- `improved-models/sigmate_models_improved_v1/squat.joblib`
- `repetition-analysis/sigmate_pushup_side_v1/push_up_side.joblib`
- `repetition-analysis/sigmate_pushup_rep_v2/pushup_repetitions.joblib`
- `trained-models-v2/sigmate_models_v2/push_up.torchscript.pt`
- `trained-models-v2/sigmate_models_v2/squat.torchscript.pt`

위 품질 분류 가중치 경로는 6개이며, 개선 묶음과 이전 묶음의 푸시업 TorchScript는 같은 가중치이므로 서로 다른 학습 가중치는 5종입니다. 별도로 `phase-counting/models/squat.json`, `phase-counting/models/push_up.json`에 학습한 두 상태 모델 파라미터를 저장했습니다. 스쿼트 stand → sit → stand, 푸시업 up → down → up이 완성되면 1회를 셉니다. MediaPipe 관절 추출 모델 `pose_landmarker_lite.task`도 각 실행 폴더에 포함했습니다. `model_inventory.json`에 경로·크기·SHA-256을 기록했습니다.

새 반복 분류기는 성능 향상이 확인되지 않아 측면 노트북의 기본 판정에 사용하지 않습니다. 기존 측면 모델로 영상 전체를 판정하고 반복별 측정치를 함께 보여줍니다. 스쿼트 개선 모델은 별도 통합 노트북에 있습니다. 앱·API나 웹캠 프로그램의 기본 모델을 자동 교체하지 않습니다.

테스트 데이터는 여러 실험에서 재사용했습니다. 정확도와 비교 대상은 각 모델의 `MODEL_CARD.md`, `results.json`, `verification.json`에서 확인하며, 서로 다른 테스트 집합의 수치를 직접 비교하지 않습니다. 반복별·관절별 오류 교정 정확도는 검증하지 않았습니다. 원본 영상과 학습용 NPZ는 포함하지 않습니다.

각 패키지의 기존 파일은 수정하지 않았습니다. `source_package.json`이 있는 폴더에서는 그 파일의 SHA-256 목록으로 원본 ZIP과 같은 바이트인지 확인할 수 있습니다. 파일 내 학습·평가 경로는 당시 RunPod의 `/workspace` 경로이므로, 전체 재학습과 평가 재현에는 해당 입력 데이터가 필요합니다. 이 목록은 전달 ZIP으로 보관한 모델을 대상으로 하며, RunPod에만 남은 모든 중간 실험 체크포인트의 보관 목록은 아닙니다.
