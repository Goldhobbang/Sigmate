# Sigmate

Sigmate는 운동 선택, 카메라 입력, 관절 추정, 반복 횟수와 자세 피드백, 운동 기록, 개인화로 이어지는 개인용 운동·식단·회복 앱을 목표로 한다. 1차 운동은 푸시업이고, 스쿼트는 같은 기록 구조로 확장할 수 있게 열어 두었다.

이 저장소는 2026-11-08(Asia/Seoul) 기준의 개발 기반이다. 아래 구현 현황과 다르면 코드를 기준으로 본다. 계획만 적힌 항목은 동작하지 않는다.

라이선스는 아직 정하지 않았다. `LICENSE` 파일은 만들지 않았다.

## 문제 정의

집에서 운동할 때 횟수와 자세를 스스로 세기 어렵고, 일반적인 코치는 그 사람의 기록과 회복 상태를 이어서 보지 못한다. Sigmate는 카메라로 관절을 읽고, 그 결과를 운동 기록과 연결하는 방향을 목표로 한다.

앱은 직접 입력한 운동 횟수를 저장한다. 세션 결과에서는 이미 촬영한 푸시업·스쿼트 영상을 서버로 보내 자세 판정과 모델 점수를 볼 수 있다. Python 데모는 웹캠과 MediaPipe Pose Landmarker로 33개 관절을 그리고, 규칙으로 푸시업·스쿼트 단계를 센다.

의학적 진단, 부상 판정, 치료 권고, 근거 없는 식단·운동 추천은 만들지 않는다.

## 핵심 기능

목표 흐름은 다음이다.

1. 사용자가 푸시업 또는 스쿼트를 고른다.
2. 카메라 프레임에서 관절 랜드마크를 얻는다.
3. 운동 단계와 반복을 세고, 검출이 불안정하면 횟수와 피드백을 보류한다.
4. 피드백은 계산에 사용한 관절과 규칙을 함께 보여 준다.
5. 운동 기록을 저장하고 다시 본다.
6. 이후 식단, 회복, 주간 요약을 개인 기록에 붙인다.

앱의 영상 자세 평가는 운동 전체 클립을 분류한다. 운동 횟수와 세션 메모는 사용자가 입력한다.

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

- 앱 카메라, 온디바이스 관절 추정, 자동 반복 카운트.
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

서버 평가에 사용되는 체크포인트, 입력 계약과 Pose Landmarker는 `ai/sigmate-ai-demo/jupyter/improved-models/`에 포함한다. 앱에서 업로드한 원본 영상과 관절 추정 파일은 분석 후 삭제한다.

## 실행법

Windows 11 PowerShell을 기준으로 한 명령은 `docs/development.md`에 있다. 이 저장소를 검증한 환경은 Linux였으므로, 플랫폼 차이와 실제로 실행한 명령도 그 문서에 구분했다.

자세 평가를 시작하려면 [Windows PowerShell 실행법](docs/development.md#앱에서-영상-자세-평가)을 참고한다. 운동 기록까지 저장하려면 PostgreSQL을 띄우고 마이그레이션한다.

## AI 파이프라인

앱의 분석에는 개선 패키지의 푸시업 TorchScript와 스쿼트 ExtraTrees 모델을 사용한다. 둘 다 영상에서 추출한 관절 특징으로 클립 단위 판정을 내린다.

- MediaPipe Pose Landmarker lite는 Google이 배포한 사전학습 관절 검출 모델이다. Sigmate가 학습하지 않았다.
- Sigmate TCN은 이후 직접 학습할 시계열 단계 분류기다. 계약 파일의 `status`는 `untrained`이고 체크포인트는 `null`이다. 라벨은 시퀀스 단위의 `extended`, `flexed`, `transition`이다. 정상/비정상 이진 라벨로 관절별 오류를 특정하지 않는다.

규칙 기반 카운터와 TCN 추론은 코드 경로가 다르다. 데모의 `--counter` 기본값은 `rule`이다. `tcn`, `stgcn`, `dtw`를 주면 사용 가능하다고 표시하지 않고 종료 코드 2로 끝난다.

상세 계약, 정규화, 참가자 단위 분할, 단일 카메라 한계는 `docs/ai-pipeline.md`에 있다.

## 향후 개발 계획

순서는 `docs/roadmap.md`에 상태와 함께 적었다. 다음 구현 우선순위는 웹캠 데모의 실제 카메라 검증, 앱과 규칙 기반 결과의 연결 방식 결정, 라벨 데이터 계약에 맞는 수집, 그 다음 TCN 학습이다. 데이터가 생기기 전에 정확도 숫자를 만들지 않는다.
