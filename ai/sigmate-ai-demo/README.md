# Sigmate AI 데모

MediaPipe Pose Landmarker로 33개 관절을 검출하고 푸시업과 스쿼트의 관절각, 반복 횟수를 표시한다. 기본 모드는 pose-only 및 규칙 카운터다. 호환 TCN 체크포인트가 있으면 `--counter tcn`으로 단계 추론과 단계 전환 카운터를 선택할 수 있다.

## 실행

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python webcam_demo.py --self-check
python webcam_demo.py --list-cameras
python webcam_demo.py --exercise push_up --camera 0
```

`Q` 또는 Esc로 종료하고 `R`로 반복 횟수를 초기화한다. `1`은 푸시업, `2`는 스쿼트다. MediaPipe 파일은 `models/`에 저장한다. 이 데모의 Python은 현지 가상환경의 3.13.2로 확인했다.

## 팀원 모델 연결

```powershell
python -m pip install -r requirements-train.txt
python webcam_demo.py --counter tcn --exercise push_up --camera 0
```

기본 파일명은 `checkpoints/tcn-pushup-v2.pt`, `checkpoints/tcn-squat-v2.pt`다. 다른 보관 경로는 `--checkpoint-dir`로 지정한다. TCN은 모델과 전처리 계약이 모두 일치할 때만 실행된다. 로드에 실패하면 사유를 출력하고 pose-only로 실행한다. 팀원 모델 연동 절차는 [후속 작업 프롬프트](../../docs/AI_AGENT_HANDOFF.md)에 있다.

## 전처리와 학습

```powershell
python src/sigmate_ai/tcn/preprocess.py --annotations data/annotations/pushup.jsonl --contract configs/tcn_pushup_v2.json --out data/processed/pushup-v2
python src/sigmate_ai/tcn/train.py --manifest data/processed/pushup-v2/manifest.jsonl --contract configs/tcn_pushup_v2.json --out checkpoints/tcn-pushup-v2.pt --device auto
python src/sigmate_ai/tcn/evaluate.py --manifest data/processed/pushup-v2/manifest.jsonl --contract configs/tcn_pushup_v2.json --checkpoint checkpoints/tcn-pushup-v2.pt --out outputs/pushup-test.json
```

전처리와 학습 출력에는 새 경로를 지정한다. 학습 파일과 함께 손실 기록 JSON과 그래프를 저장한다. 원본 영상, 참가자 라벨, 체크포인트 및 출력은 Git에 포함하지 않는다. 영상 라벨 형식과 현재 검증 상태는 [AI 파이프라인](../../docs/ai-pipeline.md)에 있다.
