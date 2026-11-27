# Sigmate AI 데모

Flutter 앱과 분리된 pose-only 웹캠 프로그램이다. MediaPipe가 배포한 Pose Landmarker lite로 33개 관절을 그리고, 푸시업과 스쿼트의 반복은 규칙으로만 센다. Sigmate TCN은 학습되지 않았다. `--counter tcn`은 체크포인트가 없다는 문장 뒤 종료 코드 2로 끝난다. ST-GCN과 DTW는 호출 시 구현되지 않았다는 오류만 낸다.

실행 절차와 이 환경에서 확인한 명령은 저장소의 `docs/development.md`에 있다. 파이프라인 계약은 `docs/ai-pipeline.md`에 있다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python webcam_demo.py --self-check
python webcam_demo.py --list-cameras
python webcam_demo.py --exercise push_up --camera 0
```

`q` 또는 Esc는 종료, `r`은 횟수 초기화, `1`은 푸시업, `2`는 스쿼트다. 검출이 불안정하면 횟수와 피드백을 보류한다. 화면에 나오는 FPS는 그 실행에서 측정한 값이다.

모델 파일은 `models/`에 받으며 Git에 커밋하지 않는다. `data/`, `checkpoints/`, `outputs/`도 커밋하지 않는다. 라벨 매니페스트 없이 `src/sigmate_ai/tcn/train.py`를 실행하면 체크포인트를 만들지 않는다.
## 주피터 반복 분석 실험

영상 업로드로 실행하는 푸시업 측면 모델과 반복 측정 도구는 [주피터 반복 분석 안내](jupyter/repetition-analysis/README.ko.md)에 있습니다. 기존 측면 모델을 기본 판정으로 유지하고, 성능 향상을 확인하지 못한 반복 분류기는 실험으로 기록했습니다. 기존 운동 단계 TCN·웹캠 데모와 별도로 실행합니다.

스쿼트 개선 모델과 이전 통합 모델을 포함한 [전체 보관 모델·노트북 목록](jupyter/README.md)도 확인할 수 있습니다.

## 운동 상태·횟수 모델

[상태·횟수 주피터 도구](jupyter/phase-counting/)는 스쿼트 sit/stand와 푸시업 down/up을 예측하는 두 모델과 완전한 상태 전환을 세는 카운터를 제공합니다. 학습 파라미터, 실행·재학습 노트북, 검토 결과를 함께 포함했습니다. 측면 영상용 초기 모델이며, 가림과 검출 누락으로 횟수가 빠질 수 있습니다.
