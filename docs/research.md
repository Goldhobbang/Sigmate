# 조사 기록

확인일: 2026-11-08 (Asia/Seoul). 이 문서는 그날 공식 문서와 설치 결과에서 확인한 사실과, 확인하지 못한 사실을 구분한다. 데이터셋 파일은 내려받지 않았다. 학습에 사용하지 않았다.

버전 숫자는 두 종류다. "설치 확인"은 이 개발 환경의 명령 출력이다. "문서 확인"은 해당 URL을 연 결과다.

## Flutter와 Dart

설치 확인: Flutter stable 3.47.9, framework revision `c197ca5199`, 2026-10-29 10:10:20 -0400. Dart 3.13.7. DevTools 2.60.0. 명령은 `flutter --version`.

문서 확인: [Supported deployment platforms](https://docs.flutter.dev/reference/supported-platforms). 페이지의 `dateModified`는 2026-09-22이고, 본문은 "As of Flutter 3.47"이다.

- Android: 지원 API 24–37, CI 테스트 24–36, 23 이하는 미지원.
- iOS: 지원 15–27, CI 테스트 18과 26, 14 이하는 미지원.
- Windows: 지원 10과 11. CI 테스트는 10.

생성한 프로젝트의 Android `minSdk`는 24, iOS `IPHONEOS_DEPLOYMENT_TARGET`은 15.0이다. 이전 Linux 확인에서는 Android·iOS 빌드를 하지 않았다. 2026-11-12 Windows 확인에서 Android debug APK를 빌드했으며, iOS 아카이브는 macOS와 Xcode가 없어 만들지 않았다.

Flutter 3.50을 stable로 보지 않는다. 이 날 stable 채널이 가리킨 SDK는 3.47.9다.

### 카메라 플러그인 (2026-11-12 추가 조사)

공식 Flutter 카메라 레시피와 pub.dev의 [`camera`](https://pub.dev/packages/camera) 패키지 문서를 확인했다. 조사 시점의 최신 안정 버전은 `0.12.2`이며, 패키지 메타데이터는 Dart `^3.12.0`, Flutter `>=3.44.0`을 요구한다. 저장소가 기준으로 삼는 Dart 3.13.7 / Flutter 3.47.9와 호환된다. 이 버전은 Android API 24+, iOS 13+, Web을 지원한다.

세션 미리보기 용도로 공식 Flutter 플러그인을 선택했다. `enableAudio: false`로 마이크를 열지 않으며, 앱 자체는 이미지·비디오 저장이나 프레임 분석을 하지 않는다. 권한 요청은 카메라 초기화 시 플러그인에 맡기고, 앱 화면에서 거부 및 접근 실패 안내를 제공한다. 패키지는 앱이 카메라 컨트롤러의 생명주기를 직접 관리해야 하므로 비활성화 때 해제하고 복귀 때 재초기화한다.

출처:

- Flutter 공식 레시피: https://docs.flutter.dev/cookbook/plugins/picture-using-camera
- 플러그인 및 권한 / 생명주기 안내: https://pub.dev/packages/camera

현재 Windows 개발 세션에서 Flutter 3.47.9 / Dart 3.13.7을 실행했고, `flutter analyze`와 Android debug APK 빌드가 통과했다. Android SDK에 부족했던 NDK, Build-Tools, API 35, CMake 구성요소는 빌드 중 SDK 도구가 설치했다. 연결된 Android 기기가 없어 권한 요청과 미리보기는 실행 확인하지 않았다. `flutter doctor -v`는 cmdline-tools 누락을 계속 보고한다.

## FastAPI, Pydantic, SQLAlchemy, Alembic, PostgreSQL

설치 확인 (`python -c` import): FastAPI 0.162.2, Pydantic 2.14.3, SQLAlchemy 2.1.8, Alembic 1.20.1, psycopg 3.3.8, Uvicorn 0.54.0. Python 3.12.3.

문서 확인: [FastAPI release notes](https://fastapi.tiangolo.com/release-notes/)의 항목 "0.162.2 (2026-11-07)". PyPI 메타데이터상 이 FastAPI는 Python 3.10 이상, Pydantic 2.9 이상을 요구한다. `pydantic-settings` 2.16.2는 Python 3.11 이상이다. SQLAlchemy 2.1.8 릴리스는 2026-11-04이고 Python 3.11 이상이다. 그래서 API 패키지의 `requires-python`은 `>=3.12`로 두었다.

Alembic은 설치본이 1.20.1이다. 문서 사이드바에서 더 높은 패치 번호가 보인 적이 있어, 저장소 핀은 설치해 마이그레이션을 실행한 1.20.1로 고정한다.

PostgreSQL: Docker Hub 공식 이미지에서 `postgres:18.6`이 `18` 및 `latest`와 같은 태그임을 확인했다. `infra/compose.yaml`은 그 태그를 쓴다. 이 환경은 컨테이너 런타임이 없어 이미지를 실행하지 못했다. 대신 Ubuntu 24.04 패키지 PostgreSQL 16.15 (`psql (PostgreSQL) 16.15 (Ubuntu 16.15-0ubuntu0.24.04.1)`)로 마이그레이션과 API를 실행했다. 16과 18의 동작 차이를 이 저장소에서 측정하지는 않았다.

## MediaPipe Pose Landmarker

문서 확인: [Pose landmark detection guide](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker). 2026-11-08에 연 페이지 설명은 전신 33개 3D 랜드마크를 Web, Android, iOS, Python에서 실시간으로 추적한다고 적는다. Python 작업 문서는 같은 날 `https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python` 에서 열었고, 정규 URL은 위 가이드로 모인다.

설치본 MediaPipe 1.2.2의 `PoseLandmark` 열거와 `landmarks.py`의 33개 이름을 `self_check`가 비교한다. 순서는 nose부터 `right_foot_index`까지다.

구현에 반영한 문서 내용:

- 정규화 랜드마크의 x, y는 이미지 너비·높이에 대한 0–1 값이다. z는 엉덩이 중점 대비 깊이로, 카메라에 가까울수록 작아지는 상대 값이다. `visibility`와 `presence`가 있다.
- 월드 랜드마크는 미터 단위이고 엉덩이 중점이 원점이다.
- 실행 모드는 `IMAGE`, `VIDEO`, `LIVE_STREAM`이다. 데모는 `VIDEO`만 쓴다. `LIVE_STREAM`은 결과 콜백이 비동기라 프레임과 오버레이를 맞추기 어렵다.
- 검출, 존재, 추적 신뢰도의 문서 기본값은 0.5다. `num_poses` 기본값은 1이다.

모델 파일은 버전 경로 `/1/`을 고정한다. `/latest/`는 쓰지 않는다.

- URL: `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task`
- 크기 5777746바이트, MD5 `04a75ddf7c811ac7a1a4523266dd7d88`, SHA-256 `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`
- 객체의 Last-Modified는 2023-04-27이다.

해시가 다르면 데모는 파일을 삭제하고 다시 받지 않은 채 실패한다. 받은 파일은 Git에 넣지 않는다.

라이선스: PyPI `mediapipe` 1.2.2 분류는 Apache-2.0이다. GitHub mediapipe 이슈 6306의 메인테이너 코멘트는 full float16 `/1/` 번들을 Apache 2.0으로 설명한다. 그 문장이 lite 번들을 따로 지목하지는 않는다. lite도 같은 버킷의 `/1/` 산출물이지만, 이 저장소는 lite 파일의 라이선스를 Apache 2.0이라고 단정하지 않는다. 앱에 번들을 넣기 전에 라이선스 파일을 다시 확인한다.

`self_check`의 합성 이미지는 사람이 아니며 `poses_image=0`이었다. 이것은 검출 정확도가 아니다. 모델 로드와 그래프 초기화만 확인한 값이다.

## 시계열 모델

TCN 구조의 참고 문헌은 Bai, Kolter, Koltun, *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling*, arXiv:1803.01271, 2018이다. 구현은 causal 합성곱과 팽창을 쓰는 작은 분류기다. 논문의 벤치마크 숫자를 Sigmate 정확도로 쓰지 않는다.

ST-GCN의 참고 문헌은 Yan, Xiong, Lin, *Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition*, AAAI 2018이다. 코드는 `NotImplementedError`만 올린다.

DTW도 같은 상태다. 정렬 구현과 임계값은 없다.

PyTorch 2.15.0은 `requirements-train.txt`의 핀이다. 이 환경에서 설치와 `import torch`는 하지 않았다. CPU와 CUDA 중 어느 휠이 받아지는지, 추론 지연이 얼마인지는 미확인이다.

## 온디바이스 런타임

문서상 ONNX Runtime Mobile의 1차 대상은 Android(Java/Kotlin), iOS(Objective-C/C), React Native다. Flutter 전용 공식 플러그인 이름은 이 조사에서 확인하지 못했다.

`flutter_onnxruntime`은 pub.dev의 서드파티 패키지다. 2026-11-08에 패키지 페이지는 ^1.8.1과 ONNX Runtime Android/iOS 1.28.0을 적고 있었다. 저장소에 의존성으로 넣지 않았다.

LiteRT는 Google의 온디바이스 런타임이다. `flutter_litert` 패키지는 자신을 `tflite_flutter`의 포크로 설명한다. Google이 배포하는 1st-party Flutter 플러그인인지는 확인하지 못했다. 따라서 앱의 자세 추론 경로는 아직 고르지 않았다.

## 데이터셋 후보

아래는 사용 후보다. 라이선스가 충돌하거나 비어 있으면 학습·재배포에 쓸 수 있다고 보지 않는다. 인원과 운동 이름은 각 출처의 문장이고, 파일을 열어 재집계하지는 않았다.

### UI-PRMD

출처: Reznik 등 논문의 PMC 페이지, PMC5773117. 2026-11-08에 본문과 Figure 1을 확인했다.

건강인 10명, 운동 10종을 각 10회, Vicon과 Kinect. 운동은 m01 deep squat, m02 hurdle step, m03 inline lunge, m04 side lunge, m05 sit to stand, m06 standing active straight leg raise, m07 standing shoulder abduction, m08 standing shoulder extension, m09 standing shoulder internal-external rotation, m10 standing shoulder scaption.

논문 본문은 데이터셋 라이선스로 PDDL 1.0을 적는다. PMC 페이지의 CC BY 4.0 링크는 논문 라이선스일 수 있어 데이터셋 라이선스와 구분한다. 현재 다운로드 URL은 이 날에 다시 열어 확인하지 않았다. 논문은 일부 Vicon 파일 누락(m03 subject 03)을 언급한다. incorrect 수행은 부상 재현이 아니다.

### ExeCheck

출처: Gu, Patel, Betke, arXiv:2412.10573. 프로젝트 페이지 `https://www.cs.bu.edu/faculty/betke/ExeChecker/`.

건강인 7명, 재활 운동 10종, 정확·오류 수행 각 5회, Azure Kinect 30fps. 32관절 중 21개를 쓴다고 논문이 적는다. Table 1의 운동은 Arm Circle, Forward Lunge, High Knee Raise, Hip Abduction, Leg Extension, Shoulder Abduction, Shoulder External Rotation, Shoulder Flexion, Side Step Squat, Squat.

데이터셋 라이선스는 확인하지 못했다. Dropbox 안내가 있다. GitHub EvenGu/ExeChecker의 MIT는 코드 라이선스이며 데이터셋 라이선스가 아니다.

### Fitness-AQA

GitHub `ParitoshParmar/Fitness-AQA`는 BackSquat, OverheadPress, BarbellRow를 다룬다. 저장소 접근 조건에 비상업 문구가 있다. Zenodo 레코드 7310289는 CC BY 4.0이다. 두 조건이 달라, 사용 가능하다고 단정하지 않는다. 피험자 수는 이 조사에서 확정하지 못했다.

### FitAQA

Hugging Face `Kelly0510/FitAQA`. 페이지는 주석과 메타데이터이며 영상 파일은 포함하지 않는다고 적는다. 주석 라이선스는 Apache-2.0. 바디웨이트 운동 30종, 참조 영상 2219, QA 5512라는 숫자는 피험자 수가 아니다. 원본 영상의 권리는 별도다.

### MM-Fit

사이트 `https://mmfit.github.io/`. 운동 10종: 스쿼트, 푸시업, 덤벨 숄더 프레스, 런지, 스탠딩 덤벨 로우, 싯업, 트라이셉 익스텐션, 바이셉 컬, 시티드 레터럴 레이즈, 점핑잭.

논문: Strömbäck, Huang, Radu, IMWUT 2020. 10명, 21세션, 약 809분, 616세트, 6160반복.

GitHub `KDMStromback/mm-fit`의 `LICENCE.txt`는 "the Software"에 대한 MIT다. 데이터셋 사이트에서 별도의 데이터 라이선스 문장은 확인하지 못했다. paperswithcode에 보이는 non-activity 11번째 라벨은 논문 문장으로 확정하지 않는다.

### HAA500

사이트 `https://www.cse.ust.hk/haa/`. 500클래스, 59.1만 개 이상의 라벨 프레임. 예시 주석에 `pushup.txt`가 있다. 사이트의 LICENSE는 "the Software"에 대한 MIT로 읽힌다. 주석은 유튜브 URL이다. 피험자 수는 미확인이다. zip은 받지 않았고, 영상 재배포 권리는 감사하지 않았다.

### KIMORE

출처: `https://vrai.dii.univpm.it/content/kimore-dataset`와 ExeCheck 논문의 인용. 78명(건강 44, 운동기능 장애 34), 요통 재활 5종. 개별 운동 이름은 이 조사에서 확정하지 못했다. RGB-D, 스켈레톤, 임상 점수가 있다고 페이지가 설명한다. 라이선스와 실제 파일 URL은 미확인이다. 다운로드하지 않았다.

### Mendeley `kgbb3yn47p` 버전 3

DOI `10.17632/kgbb3yn47p.3`. 2026-08-10 버전의 설명은 7종이다. 스탠딩 덤벨 사이드 벤드, 벤트오버 덤벨 로우, 얼터네이팅 덤벨 바이셉 컬, 스탠다드 푸시업, 스탠딩 덤벨 숄더 프레스, 바디웨이트 스쿼트, 오버헤드 덤벨 트라이셉. 26명, front/side/diagonal, good/bad.

버전 2 비교 페이지의 라이선스는 CC BY 4.0으로 보였다. 버전 3 페이지의 라이선스 필드는 이 조사의 발췌에 없어 미확인이다. 파일을 받지 않았다. good/bad 라벨을 관절별 오류 위치로 쓰지 않는다.

## 의도적으로 숫자로 적지 않은 것

웹캠 FPS, 모델 정확도, 추론 지연, 자세 점수는 측정하지 않았으므로 이 문서와 README에 없다. `self_check` 출력의 `poses_image=0`은 정확도가 아니다.
