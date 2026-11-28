# 개발 환경

기준 문서는 Windows 11의 PowerShell이다. 기존 API·AI 데모는 2026-11-08(Asia/Seoul)에 Ubuntu 24.04, Python 3.12.3, Flutter 3.47.9 환경에서 확인했다. 모바일 변경의 Windows 분석 및 Android APK 빌드 결과는 아래에 별도로 기록한다. 검증하지 않은 명령을 성공했다고 적지 않는다.

비밀 파일은 만들지 않는다. `.env.example`을 복사해 로컬에서만 덮어쓴다.

## 공통 준비

- Git
- Flutter stable 3.47.9 / Dart 3.13.7. 이번 변경은 정적 분석, Web release, Android debug APK 빌드를 통과했다.
- Python 3.12
- PostgreSQL 16 이상. Compose 파일의 이미지는 `postgres:18.6`이다. 16에서의 마이그레이션은 확인했고, 18 이미지는 이 환경에서 기동하지 못했다.
- 웹캠 데모를 사람 앞에서 돌리려면 카메라가 필요하다. 카메라가 없어도 `--self-check`와 `--list-cameras`는 실행된다.

## Windows 11 PowerShell

저장소 루트에서 시작한다.

### 데이터베이스

Docker Desktop이 있다면:

```powershell
docker compose -f infra\compose.yaml up -d
docker compose -f infra\compose.yaml ps
```

컨테이너가 건강 상태가 된 뒤 API 마이그레이션을 적용한다. Compose를 쓰지 않으면 로컬 PostgreSQL에 같은 계정과 데이터베이스를 만든다.

```powershell
# 로컬 PostgreSQL을 쓸 때만. 이미 Compose가 5432를 쓰는 경우 실행하지 않는다.
psql -U postgres -c "CREATE USER sigmate WITH PASSWORD 'sigmate_dev_password';"
psql -U postgres -c "CREATE DATABASE sigmate OWNER sigmate;"
```

비밀번호는 개발 기본값이다. 운영 값으로 쓰지 않는다.

### API

```powershell
cd services\api
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e .
Copy-Item ..\..\.env.example .env
alembic upgrade head
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

다른 터미널에서:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

`environment`는 `development`, `database`는 `ok`, `authentication`은 `not_implemented`여야 한다.

production으로 켜지지 않는지 확인하려면 새 프로세스에서만 다음을 본다. 서버가 뜨면 안 된다.

```powershell
$env:SIGMATE_APP_ENV = "production"
python -c "from app.main import app"
```

### Flutter 모바일 앱

```powershell
cd apps\mobile
flutter pub get
flutter analyze
flutter doctor -v
flutter devices
flutter run -d <android-device-id>
```

Android SDK를 설치하고 에뮬레이터를 실행하거나 USB 디버깅을 허용한 Android 기기를 연결한다. API나 PostgreSQL은 앱 실행에 필요하지 않다. Android 패키지 빌드는 다음 명령으로 확인한다.

```powershell
flutter build apk --debug
```

첫 온보딩을 완료하고 운동을 선택하면 촬영 위치 안내 후 세션 화면으로 이동한다. 카메라 권한은 세션 화면에서 요청한다. 권한 거부 시 Android 설정 > 앱 > Sigmate > 권한에서 변경한 뒤 다시 시도한다. 실제 카메라 접근은 Android 기기 또는 카메라가 있는 에뮬레이터에서 확인한다. 영상은 저장되지 않는다.

웹 미리보기는 `flutter run -d chrome`으로 시작할 수 있다. 브라우저 권한과 HTTPS/localhost 조건에 따라 카메라 접근이 달라질 수 있으므로 실제 권한 동작의 검증 대상은 Android다.

### Python 데모

```powershell
cd ai\sigmate-ai-demo
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python webcam_demo.py --self-check
python webcam_demo.py --list-cameras
python webcam_demo.py --exercise push_up
```

처음 실행은 Pose Landmarker lite를 내려받는다. 해시가 맞을 때만 `models\pose_landmarker_lite.task`로 저장한다. `q` 또는 Esc로 종료, `r`로 횟수 초기화, `1`은 푸시업, `2`는 스쿼트다.

다음 명령은 실패가 정상이다. 종료 코드 2이고 체크포인트를 만들지 않는다.

```powershell
python webcam_demo.py --counter tcn
python src\sigmate_ai\tcn\train.py --manifest data\missing.jsonl --contract configs\tcn_pushup_v1.json --out checkpoints\should-not-exist.pt
```

학습 의존성은 라벨이 준비된 뒤에만 설치한다.

```powershell
pip install -r requirements-train.txt
```

이 환경에서는 그 설치를 하지 않았다.

## 이 Linux 검증 환경과의 차이

가상 환경 활성화는 `.\.venv\Scripts\Activate.ps1` 대신 `source .venv/bin/activate`다. 경로 구분자는 `/`다.

이 머신에는 Docker 데몬이 없었다. PostgreSQL 16.15를 패키지로 설치하고 계정 `sigmate`, 비밀번호 `sigmate_dev_password`, 데이터베이스 `sigmate`를 만든 뒤 `alembic upgrade head`를 실행했다. Compose 파일의 18.6 이미지와 같다고 보지 않는다.

Flutter SDK는 `$HOME/sdk/flutter`에 두었고, stable 3.47.9 아카이브의 SHA-256 `25ed8c3c29d51a7353f2a944310b478af8214920639524b19c50a19e6c044c5a`와 일치하는 파일을 풀었다. `flutter analyze`는 이슈 0으로 끝났고, `flutter build web --release`도 끝났다. Wasm dry-run 경고만 있었다. Android·iOS 빌드는 하지 않았다.

웹캠 장치 파일은 없었다. `--list-cameras`는 `cameras=none`과 종료 코드 0이다. OpenCV는 없는 인덱스를 살필 때 `obsensor_uvc_stream_channel` ERROR 로그를 남긴다. 인덱스 99로 열면 한국어 `CameraError`와 종료 코드 1이다. `--self-check`는 `self_check=ok`였다. 출력의 `poses_image=0`은 합성 이미지에 사람이 없다는 뜻이며 정확도가 아니다.

API는 `127.0.0.1:8000`에서 다음을 확인했다.

- `GET /health` 200, 데이터베이스 ok.
- 오프셋이 있는 시각은 UTC로 저장된다. `+09:00` 20:00은 `11:00:00Z`로 읽혔다.
- 오프셋이 없는 시각과 음수 횟수는 422.
- 없는 세션 id는 404.
- `POST /api/v1/auth/token`은 501.
- `GET /api/v1/exercises`의 `pose_analysis`는 `not_connected`.

브라우저에서 수행했던 기존 앱 확인은 이 문서 하단의 과거 개발 기록이다. 이번 앱 변경에서 운동 세션은 서버 대신 로컬 저장을 사용한다. Android 카메라·권한 동작은 별도 확인이 필요하다.

## macOS

가상 환경 활성화는 `source .venv/bin/activate`다. iOS 빌드는 Xcode와 CocoaPods 또는 Swift Package 통합이 필요하다. 이 환경은 macOS가 아니어서 `flutter build ios`를 실행하지 않았다. 카메라 백엔드는 DirectShow가 아니라 OpenCV 기본값이다.

## 수동 확인 시나리오

`apps/mobile`에서 `flutter test`로 규칙 카운터와 로컬 저장 단위 테스트를 돌린다. 화면 동작은 아래를 직접 보면 된다.

1. 온보딩 완료 뒤 앱을 다시 열어도 홈이 보이는지.
2. 푸시업과 스쿼트 준비 안내에서 촬영 위치와 주의사항이 각기 맞는지.
3. 세션 시작 후 타이머 일시정지/재개가 동작하고 일시정지 시간은 경과 시간에서 제외되는지.
4. Android 카메라 권한 허용 시 미리보기가 보이고, 거부 또는 장치 미검출 시 재시도 안내가 표시되는지.
5. 손대지 않은 자동 횟수는 "규칙 기반 자동 측정", +/-로 고친 횟수는 "직접 입력"으로 결과와 기록에 남고, 횟수가 없으면 비어 있는지.
6. 세션 종료 후 저장을 눌렀을 때 기록 목록과 상세 화면에 운동 종류·날짜·시간이 남는지. 앱을 다시 시작해도 유지되는지.
7. 설정에서 운동 기록 삭제를 취소하거나 확인했을 때 해당 기록만 보존/삭제되는지.
8. 식단·회복 로컬 저장과 기존 API 및 Python 데모 기능이 변경되지 않았는지.

## 이번 Windows 세션의 Flutter 검증

- Flutter 3.47.9 / Dart 3.13.7 실행.
- `flutter pub get` 성공. `camera` 0.12.2와 해당 플랫폼 구현을 lockfile에 기록.
- `flutter analyze`: 이슈 없음.
- `flutter build web --release`: 성공.
- `flutter build apk --debug`: 성공. APK는 `apps\mobile\build\app\outputs\flutter-apk\app-debug.apk`에 생성.
- `flutter doctor -v`는 Android cmdline-tools 누락을 보고했으며, 실행 가능한 Android 기기/에뮬레이터는 연결되지 않았다.

## 하지 않은 검증

- `postgres:18.6` 컨테이너 기동.
- 실제 Android 기기/에뮬레이터의 카메라 권한과 미리보기.
- iOS 아카이브.
- Python 데모에서 실제 웹캠 앞의 스켈레톤과 횟수.
- `import torch`와 CUDA 사용 가능 여부.
- 데이터셋 파일 다운로드와 학습.
