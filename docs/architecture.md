# 아키텍처

확인일: 2026-11-12 (Asia/Seoul). 앱의 실행 경로와 별도 서버·AI 개발 기반을 구분한다.

## 구성 요소

```text
Flutter 앱 (apps/mobile)
  Navigator / Material 3 / Provider
    ├─ CameraPreviewPanel ─► camera plugin ─► 기기 카메라 (미리보기만)
    ├─ AppController ─────► LocalStore ─────► 기기 로컬 (운동, 식단, 회복, 온보딩)
    └─ ExerciseAnalyzer ──► MediaPipePoseAnalyzer (MediaPipe 관절 추정 + 규칙 카운터)

개발 API (services/api)
  FastAPI ─► PostgreSQL (앱 세션 화면과 아직 연결되지 않음)

Python 데모 (ai/sigmate-ai-demo)
  웹캠 ─► MediaPipe Pose Landmarker ─► 규칙 기반 단계 기계
  라벨 매니페스트 ─► TCN 학습 코드 (체크포인트가 없으면 실행하지 않음)
```

앱, 개발 API, Python 데모는 서로 연결되지 않은 별도 구성이다. 앱의 세션 기록은 `shared_preferences`에 로컬 저장하고, 반복 횟수 출처는 `manual`뿐이다. 입력하지 않은 반복 횟수는 `null`로 둔다. 데모 결과가 앱으로 전송되지 않는다.

## 앱

`AppController`가 온보딩 상태, 로컬 세션, 식단·회복을 가진다. `LocalStore`가 `shared_preferences`의 직렬화를 담당한다. 설정에서 운동 기록만 확인을 거쳐 삭제할 수 있다. 저장소에는 향후 연동을 위한 `ApiClient`와 FastAPI가 남아 있지만 현재 앱의 기록 작업은 호출하지 않는다.

너비 840 미만은 하단 `NavigationBar`, 그 이상은 `NavigationRail`이다. 본문 열은 최대 520으로 두어 모바일 우선을 유지한다.

온보딩은 `LocalStore`에 완료 상태를 저장한다. 운동 선택 후 준비 화면에서 촬영 위치와 주의사항을 읽고 세션을 연다. `CameraPreviewPanel`은 후면 카메라를 우선하고 오디오를 끈다. 앱이 비활성화되면 카메라를 해제하고 다시 활성화되면 초기화한다. 권한 거부, 카메라 없음, 초기화 실패는 세션 화면에 안내한다.

세션 시간은 `Stopwatch`로 측정해 일시정지 구간과 앱이 비활성화된 시간을 제외한다. 반복 수는 사용자가 버튼으로 입력하며, 입력이 없으면 저장하지 않는다. 종료 결과를 확인한 뒤 사용자가 저장을 눌러야 로컬 기록에 반영된다. 카메라 프레임은 미리보기 외에 전달하거나 저장하지 않는다.

`ExerciseAnalyzer`는 `CameraImage` 스트림을 받고 분석 스냅샷을 내보내는 계약이다. `MediaPipePoseAnalyzer`가 이를 구현해 세션 화면의 카메라 패널에 연결되어 있다. 관절 좌표는 MediaPipe Pose Landmarker에서, 반복 횟수는 관절 각도 규칙(`RuleRepCounter`)에서 나온다. 가짜 분석 결과와 Mock 구현은 두지 않는다.

## API와 데이터베이스

개발 전용이다. 설정 로딩 시 `SIGMATE_APP_ENV`가 `development`가 아니면 예외로 프로세스가 뜨지 않는다. CORS는 `localhost`, `127.0.0.1`, `::1`만 정규식으로 허용한다. 자격 증명 쿠키는 허용하지 않는다.

| 메서드 | 경로 | 동작 |
| --- | --- | --- |
| GET | `/health` | `SELECT 1`. 성공 200, DB 실패 503. `authentication`은 `not_implemented`. |
| GET | `/api/v1/exercises` | 정적 카탈로그. `pose_analysis`는 `not_connected`. |
| POST | `/api/v1/exercise-sessions` | 세션 저장. 201. |
| GET | `/api/v1/exercise-sessions` | `started_at` 내림차순, 이어서 `created_at` 내림차순. |
| GET | `/api/v1/exercise-sessions/{id}` | 단건. 없으면 404. |
| POST | `/api/v1/auth/token` | 501 `auth_not_implemented`. |

요청 본문은 추가 필드를 거부한다. 시각은 오프셋이 있는 ISO 8601만 받고 UTC로 바꾼 뒤 `timestamptz`에 저장한다. 오프셋이 없는 시각은 422다. 메모는 2000자, 횟수는 0 이상 10000 이하다.

`repetition_count_source`는 `manual`, `rule_based`, `tcn` 중 하나다. 서버는 이 값을 검증하지 않고, 자세를 계산하지 않는다. 현재 모바일 앱은 세션 API를 호출하지 않는다. 향후 연결하더라도 실제로 산출한 값만 해당 출처와 함께 보낸다. 로그에는 세션 id, 운동, 출처만 남기고 메모 본문은 남기지 않는다. 요청 미들웨어는 본문을 기록하지 않는다.

테이블은 `exercise_sessions` 하나다. 마이그레이션은 `services/api/alembic/versions/20261108_0001_create_exercise_sessions.py`다.

## Python 데모

`webcam_demo.py`가 카메라를 연다. Windows에서는 DirectShow를 우선하고, 그 외에는 OpenCV 기본 백엔드를 쓴다. 프레임을 30회 연속으로 읽지 못하면 종료한다. `q` 또는 Esc로 정상 종료하며 캡처와 랜드마커를 해제한다.

추론 모드는 MediaPipe `VIDEO`와 CPU delegate다. 모든 프레임을 처리하고 타임스탬프는 단조 증가한다. `LIVE_STREAM`은 비동기 콜백이라 이 데모에서는 쓰지 않는다. 기본 검출·존재·추적 신뢰도는 0.5이고 포즈 수는 1이다. 이 값은 `configs/pose_runtime.json`에 있다.

관절이 33개가 아니거나 가시성·존재 확률이 기준 미만이거나 좌우 각도 차가 35도를 넘으면 카운터는 `withheld`가 되고 횟수가 늘지 않는다. 한 쪽만 보이면 그 쪽 각도를 쓴다. 각도는 월드 좌표가 있으면 그 좌표로, 없으면 정규화 이미지 좌표로 계산한다.

푸시업 게이트는 팔꿈치 95도 이하를 굽힘, 155도 이상을 폄으로 본다. 스쿼트는 무릎 100도 이하와 160도 이상이다. 같은 관찰이 4프레임 이어져야 단계가 확정되고, 굽힘이 확정된 뒤 폄이 확정될 때만 1회가 증가한다. 이 숫자는 검증되지 않은 시작값이다.

TCN, ST-GCN, DTW 클래스는 별도 모듈이다. ST-GCN과 DTW의 공개 메서드는 `NotImplementedError`를 낸다.

## 온디바이스로 가는 경로

Android·iOS에서는 `flutter_pose_detection` 플러그인으로 MediaPipe Pose Landmarker를 실행하고 규칙 카운터로 반복을 센다. 학습 모델 런타임(TCN 등)은 아직 넣지 않았다.

1. Python에서 합의한 특징 계약(`joint_order`, 정규화, 윈도우, 라벨, 모델 버전)으로 TCN을 학습한다.
2. 학습된 가중치만 ONNX로 내보낸다. MediaPipe `.task` 번들과 ONNX 파일을 섞지 않는다.
3. 모바일에서는 카메라 프레임에서 관절을 먼저 구한다. 후보 런타임은 MediaPipe의 Android/iOS Pose Landmarker, 또는 동일 랜드마크 계약을 만족하는 다른 검출기다.
4. 단계 분류만 온디바이스 런타임으로 돌린다. 공식 ONNX Runtime은 Android Java/Kotlin, iOS Objective-C/C, React Native를 문서화한다. Flutter용 `flutter_onnxruntime`은 서드파티 패키지다. LiteRT는 Google의 런타임이고, `flutter_litert`는 `tflite_flutter` 포크를 자칭한다. Google 1st-party Flutter 플러그인은 이 조사에서 확인하지 못했다. 패키지를 고르기 전에 유지보수와 라이선스를 다시 확인한다.
5. 앱이 서버에 횟수를 보낼 때는 `repetition_count_source`를 `rule_based` 또는 `tcn`으로 선언할 수 있다. 서버가 그 출처를 믿도록 만드는 인증과 모델 버전 검증은 그 이후에 설계한다.

분석 경로가 구현되고 검증되기 전까지 운동 화면에서 자동 분석이나 자세 점수가 제공된다고 표시하지 않는다.
