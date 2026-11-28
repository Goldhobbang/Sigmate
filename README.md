# Sigmate

Sigmate는 운동 선택, 카메라 입력, 관절 추정, 반복 횟수와 자세 피드백, 운동 기록, 개인화로 이어지는 개인용 운동·식단·회복 앱을 목표로 한다. 1차 운동은 푸시업이고, 스쿼트는 같은 기록 구조로 확장할 수 있게 열어 두었다.

이 저장소는 2026-11-12(Asia/Seoul) 기준의 개발 기반이다. 아래 구현 현황과 다르면 코드를 기준으로 본다. 계획만 적힌 항목은 동작하지 않는다.

라이선스는 아직 정하지 않았다. `LICENSE` 파일은 만들지 않았다.

## 문제 정의

집에서 운동할 때 횟수와 자세를 스스로 세기 어렵고, 일반적인 코치는 그 사람의 기록과 회복 상태를 이어서 보지 못한다. Sigmate는 카메라로 관절을 읽고, 그 결과를 운동 기록과 연결하는 방향을 목표로 한다.

현재 모바일 앱은 운동 카메라 미리보기, MediaPipe Pose Landmarker(플러그인 `flutter_pose_detection`) 기반 온디바이스 관절 추정, 관절 각도 규칙으로 센 반복 횟수, 로컬 기록을 제공한다. 학습된 자세 점수는 없다. Python 웹캠 데모는 별도의 실행 경로이며 모바일 앱이나 서버 기록과 연결되지 않는다.

의학적 진단, 부상 판정, 치료 권고, 근거 없는 식단·운동 추천은 만들지 않는다.

## 핵심 기능

목표 흐름은 다음이다.

1. 사용자가 푸시업 또는 스쿼트를 고른다.
2. 카메라 프레임에서 관절 랜드마크를 얻는다.
3. 운동 단계와 반복을 세고, 검출이 불안정하면 횟수와 피드백을 보류한다.
4. 피드백은 계산에 사용한 관절과 규칙을 함께 보여 준다.
5. 운동 기록을 저장하고 다시 본다.
6. 이후 식단, 회복, 주간 요약을 개인 기록에 붙인다.

모바일 앱은 팔꿈치(푸시업)·무릎(스쿼트) 각도 규칙으로 반복을 센다. 임계값은 Python 데모의 `pose_runtime.json`과 같은 검증되지 않은 시작값이다. 사용자가 +/-로 고치면 그 값을 `manual`로, 고치지 않으면 `rule_based`로 출처를 함께 저장한다.

## 앱 구현 현황

모바일 앱은 다음을 제공한다.

- 온보딩, 운동 선택과 운동별 촬영 안내, 홈, 세션 결과, 기록 상세, 식단·회복, 설정 화면.
- Android/iOS 카메라 미리보기와 세션 시간, 일시정지·재개·종료. 앱은 영상을 저장하거나 전송하지 않는다.
- 운동 시간과 반복 횟수(규칙 기반 자동 측정 또는 직접 입력)를 출처와 함께 기기에 저장한다. 횟수가 없는 세션은 비워 둔다.
- 식단·회복 기록도 기기 로컬에 저장한다. 추천이나 진단을 하지 않는다.
- Material 3 기반 공통 테마, 재사용 카드, 모바일 우선 최대 너비, 넓은 화면용 NavigationRail.
- `MediaPipePoseAnalyzer`가 카메라 프레임을 관절 좌표로 바꾸고 규칙 카운터에 넘긴다. 실제 Android 기기에서의 정확도는 측정하지 않았다.

`flutter analyze`와 Android debug APK 빌드는 통과했다. 실제 Android 기기에서의 카메라·권한 동작과 iOS 빌드는 별도 확인이 필요하다.

저장소의 기존 서버·데모 구성은 앱의 실행에 필요하지 않으며 이번 변경에서 연결하거나 확장하지 않았다.

아직 없는 것:

- 자세 점수, 학습 모델 기반 반복 카운트.
- 학습된 Sigmate TCN, ST-GCN, DTW. 체크포인트가 없으므로 사용할 수 있다고 표시하지 않는다.
- 완성된 JWT 인증. `POST /api/v1/auth/token`은 501을 반환한다.
- 식단 가이드, 회복 처방, 자동 주간 리포트.
- Docker Compose로 PostgreSQL 18.6을 실제로 기동한 검증. Compose 파일만 있다.

기존 Python pose-only 데모와 TCN 학습 골격은 저장소에 별도로 남아 있다. 이번 앱 작업에서는 모델·학습·추론 코드를 변경하지 않았다.

## 기술 스택

버전 출처와 카메라 플러그인 선택 근거는 `docs/research.md`에 있다.

작은 앱의 화면 전환은 Flutter Navigator를 사용한다. 별도 라우팅 패키지는 추가하지 않았다. 카메라 권한은 `permission_handler`로 요청하며, Android·iOS의 플랫폼 설명을 함께 구성했다. FastAPI용 `ApiClient`는 저장소에 남아 있지만 현재 앱 운동 기록 흐름은 로컬에서 끝난다.

| 영역 | 선택 |
| --- | --- |
| 앱 | Flutter 3.47.9 stable, Dart 3.13.7. 상태 관리는 기존 `provider`의 `ChangeNotifier`, 카메라는 Flutter 팀이 유지하는 `camera` 0.12.2, 로컬 저장은 `shared_preferences`. |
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

Flutter 앱은 API나 데이터베이스 없이 실행할 수 있다. Android 실행과 카메라 수동 확인 방법은 `docs/development.md`를 따른다. API와 Python 데모는 저장소에 별도 개발 대상으로 남아 있다.

## AI 파이프라인

두 모델을 구분한다.

- MediaPipe Pose Landmarker lite는 Google이 배포한 사전학습 관절 검출 모델이다. Sigmate가 학습하지 않았다.
- Sigmate TCN은 이후 직접 학습할 시계열 단계 분류기다. 계약 파일의 `status`는 `untrained`이고 체크포인트는 `null`이다. 라벨은 시퀀스 단위의 `extended`, `flexed`, `transition`이다. 정상/비정상 이진 라벨로 관절별 오류를 특정하지 않는다.

규칙 기반 카운터와 TCN 추론은 코드 경로가 다르다. 데모의 `--counter` 기본값은 `rule`이다. `tcn`, `stgcn`, `dtw`를 주면 사용 가능하다고 표시하지 않고 종료 코드 2로 끝난다.

상세 계약, 정규화, 참가자 단위 분할, 단일 카메라 한계는 `docs/ai-pipeline.md`에 있다.

## 향후 개발 계획

순서는 `docs/roadmap.md`에 상태와 함께 적었다. 다음 구현 우선순위는 웹캠 데모의 실제 카메라 검증, 앱과 규칙 기반 결과의 연결 방식 결정, 라벨 데이터 계약에 맞는 수집, 그 다음 TCN 학습이다. 데이터가 생기기 전에 정확도 숫자를 만들지 않는다.
