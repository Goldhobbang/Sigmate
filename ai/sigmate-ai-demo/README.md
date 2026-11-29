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

## MM-Fit DTW coach

The default mode now loads small references in `artifacts/mmfit`. Use
`--exercise push_up|squat --source path.mp4 --headless --output-dir NEW_DIRECTORY`
for video, or `--camera 0` for a webcam. Supply `--font` for a Korean font if
the operating system has none. Each session saves an overlay MP4, per-frame
JSONL, repetition JSON and CSV. `--counter rule` retains the old counter.
Install `requirements-coach.txt` in a dedicated venv. See
[the training record](../../docs/training/README.md) for full commands,
participant-disjoint metrics and unresolved depth/ROM detection failures.
This supersedes earlier statements here that DTW/video recording is unavailable.

## Good-only deviation coach

The binary classifier has been replaced by participant-held-out good-only DTW phase/joint envelopes. See [current execution commands and data restrictions](../../README.md#좋은-자세-기준선과-어긋남-점수) and [research metrics](../../docs/research.md). The default coach exports deviation_score and joint_phase_feedback; 100 is the good calibration q95, never a bad probability. Use --profile table_push_up for hands-on-table push-ups.
