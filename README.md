# Sigmate

Sigmate는 운동 선택, 카메라 입력, 관절 추정, 반복 횟수와 자세 피드백, 운동 기록, 개인화로 이어지는 개인용 운동·식단·회복 앱을 목표로 한다. 1차 운동은 푸시업이고, 스쿼트는 같은 기록 구조로 확장할 수 있게 열어 두었다.

이 저장소는 2026-11-08(Asia/Seoul) 기준의 개발 기반이다. 아래 구현 현황과 다르면 코드를 기준으로 본다. 계획만 적힌 항목은 동작하지 않는다.

라이선스는 아직 정하지 않았다. `LICENSE` 파일은 만들지 않았다.

## 문제 정의

집에서 운동할 때 횟수와 자세를 스스로 세기 어렵고, 일반적인 코치는 그 사람의 기록과 회복 상태를 이어서 보지 못한다. Sigmate는 카메라로 관절을 읽고, 그 결과를 운동 기록과 연결하는 방향을 목표로 한다.

현재 빌드는 그 경로의 앞부분만 갖춘다. 앱은 사용자가 직접 입력한 횟수만 서버에 저장한다. Python 데모는 웹캠과 MediaPipe Pose Landmarker로 33개 관절을 그리고, 규칙으로 푸시업·스쿼트 단계를 센다. 두 경로는 아직 연결되지 않았다.

의학적 진단, 부상 판정, 치료 권고, 근거 없는 식단·운동 추천은 만들지 않는다.

## 핵심 기능

목표 흐름은 다음이다.

1. 사용자가 푸시업 또는 스쿼트를 고른다.
2. 카메라 프레임에서 관절 랜드마크를 얻는다.
3. 운동 단계와 반복을 세고, 검출이 불안정하면 횟수와 피드백을 보류한다.
4. 피드백은 계산에 사용한 관절과 규칙을 함께 보여 준다.
5. 운동 기록을 저장하고 다시 본다.
6. 이후 식단, 회복, 주간 요약을 개인 기록에 붙인다.

1차 구현에서 앱이 실제로 하는 일은 3번과 4번을 제외한 기록이다. 3번과 4번의 규칙 기반 버전은 별도의 Python 웹캠 데모에만 있다.

## 실제 구현 현황

완료되어 이 환경에서 실행을 확인한 것:

- Flutter 앱의 홈, 운동 선택, 수동 세션, 세션 결과, 기록, 식단, 회복, 설정 화면과 이동.
- 운동 세션만 FastAPI로 저장·조회. 화면 시각은 기기 시간대, 저장 시각은 UTC.
- 식단과 회복은 기기 로컬 저장. 서버로 보내지 않으며 추천이나 진단을 하지 않는다.
- 개발용 PostgreSQL 스키마와 Alembic 마이그레이션. 이 환경에서는 Ubuntu PostgreSQL 16.15로 확인했다.
- `SIGMATE_APP_ENV`가 `development`가 아니면 API 프로세스가 시작되지 않는다.
- Python pose-only 데모. MediaPipe 사전학습 Pose Landmarker lite로 스켈레톤, 관절각, 검출 신뢰도, 측정 FPS를 표시하고 규칙 기반 카운터를 돌린다.
- TCN 학습 코드는 라벨 매니페스트와 체크포인트가 없으면 학습·평가 파일을 만들지 않고 종료한다.

아직 없는 것:

- 앱 카메라, 온디바이스 관절 추정, 자세 점수, 자동 반복 카운트.
- 학습된 Sigmate TCN, ST-GCN, DTW. 체크포인트가 없으므로 사용할 수 있다고 표시하지 않는다.
- 완성된 JWT 인증. `POST /api/v1/auth/token`은 501을 반환한다.
- 식단 가이드, 회복 처방, 자동 주간 리포트.
- Android APK, iOS 빌드. 이 환경에 Android SDK와 Xcode가 없다.
- Docker Compose로 PostgreSQL 18.6을 실제로 기동한 검증. Compose 파일만 있다.

## 기술 스택

버전은 2026-11-08에 이 환경에 설치해 확인한 값이다. 출처는 `docs/research.md`에 있다.

| 영역 | 선택 |
| --- | --- |
| 앱 | Flutter 3.47.9 stable, Dart 3.13.7. 상태 관리는 `provider`의 `ChangeNotifier`. HTTP는 `http` 패키지. |
| API | FastAPI 0.162.2, Pydantic 2.14.3, SQLAlchemy 2.1.8, Alembic 1.20.1, psycopg 3.3.8, Uvicorn 0.54.0. Python 3.12. |
| 데이터베이스 | 개발용 PostgreSQL. Compose 이미지는 `postgres:18.6`. 이 환경의 실행 검증은 PostgreSQL 16.15. |
| 자세 데모 | MediaPipe 1.2.2, OpenCV 5.0.0 (`opencv-python` 5.0.0.93), NumPy 2.5.4, Pillow 13.0.0. |
| 이후 학습 | PyTorch 2.15.0은 `requirements-train.txt`에만 고정. 이 환경에서 import는 하지 않았다. |

## 디렉터리 구조

```text
README.md
.editorconfig
.env.example
.gitignore
docs/
  architecture.md
  roadmap.md
  research.md
  data-policy.md
  ai-pipeline.md
  development.md
apps/mobile/          Flutter 앱
services/api/         FastAPI
ai/sigmate-ai-demo/   웹캠 pose-only 데모와 TCN 학습 골격
infra/compose.yaml    개발용 PostgreSQL
```

학습 원본, 영상, `*.task` 모델, 체크포인트, `.env`는 Git에 넣지 않는다. Pose Landmarker 파일은 데모가 처음 실행될 때 고정 URL에서 받고 해시를 검사한다.

## 실행법

Windows 11 PowerShell을 기준으로 한 명령은 `docs/development.md`에 있다. 이 저장소를 검증한 환경은 Linux였으므로, 플랫폼 차이와 실제로 실행한 명령도 그 문서에 구분했다.

앱과 API를 같이 보려면 PostgreSQL을 띄우고 마이그레이션한 뒤 API를 `127.0.0.1:8000`에 두고, Flutter 앱의 기본 API 주소가 그 값을 가리키게 한다. Python 데모는 API 없이 단독으로 실행한다.

## AI 파이프라인

두 모델을 구분한다.

- MediaPipe Pose Landmarker lite는 Google이 배포한 사전학습 관절 검출 모델이다. Sigmate가 학습하지 않았다.
- Sigmate TCN은 이후 직접 학습할 시계열 단계 분류기다. 계약 파일의 `status`는 `untrained`이고 체크포인트는 `null`이다. 라벨은 시퀀스 단위의 `extended`, `flexed`, `transition`이다. 정상/비정상 이진 라벨로 관절별 오류를 특정하지 않는다.

규칙 기반 카운터와 TCN 추론은 코드 경로가 다르다. 데모의 `--counter` 기본값은 `rule`이다. `tcn`, `stgcn`, `dtw`를 주면 사용 가능하다고 표시하지 않고 종료 코드 2로 끝난다.

상세 계약, 정규화, 참가자 단위 분할, 단일 카메라 한계는 `docs/ai-pipeline.md`에 있다.

## 향후 개발 계획

순서는 `docs/roadmap.md`에 상태와 함께 적었다. 다음 구현 우선순위는 웹캠 데모의 실제 카메라 검증, 앱과 규칙 기반 결과의 연결 방식 결정, 라벨 데이터 계약에 맞는 수집, 그 다음 TCN 학습이다. 데이터가 생기기 전에 정확도 숫자를 만들지 않는다.

## MM-Fit 모범 시퀀스 코치 (Python 웹캠/영상)

Python 데모의 기본 모드는 이제 `dtw`다. 푸시업·스쿼트 모범 시퀀스 JSON,
적응형 카운팅, 관절·방향별 한글 큐, `--source path.mp4`, 오버레이 영상과
회차별 JSON/CSV 저장을 제공한다. 기존 `--counter rule`은 유지한다.
이 변경은 Python 데모에 적용되며 Flutter 앱에는 연결하지 않았다.

실행법, 참가자 홀드아웃 지표, 합성 오류 평가의 한계와 안전 규칙은
[docs/training/README.md](docs/training/README.md)를 따른다. 기존 문서의
"DTW 미구현" 설명은 이 모드에는 해당하지 않는다. 깊이 부족·가동범위 부족
검출은 이번 합성 평가에서 실패했으므로 신뢰할 수 있는 기능으로 표시하지 않는다.

## Flutter 온디바이스 코치 v2

`apps/mobile` 세션 화면에 ML Kit 카메라 분석, 모범 JSON 에셋, 실시간 카운트,
관절 하이라이트·한글 큐와 회차별 로컬 JSON 요약을 연결했다. Debug 빌드에서는
Android 영상 파일 입력도 선택할 수 있다. Python 코치는 짧은 포즈 단절,
레터박스 텍스트, 측면 valgus 오탐과 깊이·ROM 판정을 수정했다.

검증 범위·남은 오탐·실기기 및 APK 상태는
[2차 작업 기록](docs/training/phase2/README.md)을 따른다.

## Mendeley good/bad 실험 모델

Mendeley v3의 푸시업·스쿼트 270개 유효 클립에서 2,836회차를 추출하고
참가자 홀드아웃으로 평가했다. 작은 CNN도 비교했으나 3라운드까지 개선이
없어 LogReg 기준선을 선택했다. **푸시업 분류 성능은 낮아 실험적 참고용이다.**

Flutter와 Python에서 동일한 경량 JSON 모델로 회차별 good/bad 확률과 시점을
표시한다. 기존 MM-Fit 관절 규칙은 기본값으로 보존하며, 합성 평가가 나빠진
시점별 새 템플릿은 명시적인 실험 옵션으로만 제공한다. 모델 확률은 관절별
오류 정답이나 의학적 판단이 아니다.

[결과와 한계](docs/training/mendeley-results.md),
[방법·재현 계약](docs/training/mendeley-method.md),
[데이터·라이선스](docs/training/datasets.md)를 참고한다.
