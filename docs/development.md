# 개발 환경

기준 문서는 Windows 11의 PowerShell이다. 이 저장소를 2026-11-08(Asia/Seoul)에 실행 확인한 환경은 Ubuntu 24.04, Python 3.12.3, Flutter 3.47.9다. 그 차이는 각 절의 끝에 적었다. 검증하지 않은 명령을 성공했다고 적지 않는다.

비밀 파일은 만들지 않는다. `.env.example`을 복사해 로컬에서만 덮어쓴다.

## 공통 준비

- Git
- Flutter stable. 이 저장소는 3.47.9와 Dart 3.13.7로 분석과 웹 빌드를 통과했다.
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

### Flutter

```powershell
cd apps\mobile
flutter pub get
flutter analyze
flutter run -d windows
```

Windows 데스크톱 기기가 없으면 `flutter devices`로 사용 가능한 장치를 확인한다. Android 기기라면 `flutter run`만으로도 된다. 웹으로 보려면:

```powershell
flutter run -d chrome
```

기본 API 주소는 `http://127.0.0.1:8000`이다. 설정 화면에서 바꿀 수 있다. Chrome이 다른 호스트에서 페이지를 열면 앱의 CORS 정규식 안으로 들어와야 한다. 현재 허용은 localhost, 127.0.0.1, ::1뿐이다.

### 앱에서 영상 자세 평가

`codex/sigmate-pose-scoring` 브랜치의 저장소 루트에서 시작한다. Python 3.12와
Flutter 3.47.9가 필요하다. 터미널 두 개에서 서버와 앱을 각각 실행한다.

**터미널 1 · 분석 API**

```powershell
cd services/api
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[pose]"
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Linux에서는 MediaPipe 실행에 OpenGL ES 런타임(`libGLESv2.so.2`, Debian/Ubuntu의 `libgles2`)이 필요하다.
자세 평가만 확인할 때는 PostgreSQL 없이 실행할 수 있다. 운동 기록도 저장하려면 위
데이터베이스 절차에 따라 PostgreSQL을 띄우고 Alembic 마이그레이션을 실행한다.

**터미널 2 · 앱**

```powershell
cd apps/mobile
flutter pub get
flutter run -d chrome
```

기본 API 주소는 `http://127.0.0.1:8000`이다. 운동을 시작하고 종료한 뒤
**세션 결과 → 영상 자세 평가 → 영상 선택 및 분석**으로 이동한다. 운동자 한 명의
전신과 동작이 보이는 3~20초 영상(MP4·MOV·WebM, 20 MB 이하, 15 FPS 이상)을 선택한다.
시연 영상은 완전한 운동 동작이 담기도록 잘라 둔다.

푸시업 TorchScript와 스쿼트 ExtraTrees 모델은 둘 다 저장소의
`ai/sigmate-ai-demo/jupyter/improved-models/`에서 읽는다. 점수는 영상 전체의 good
분류 출력을 0~100으로 변환한 값이다. 자세 모델이 판정을 보류하면 점수를 표시하지 않는다.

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

브라우저에서는 웹 릴리스를 열고 홈의 API 연결, 수동 푸시업 2회 저장, 기록 목록, 식단의 잘못된 열량 거절과 430kcal 로컬 저장, 새로고침 뒤 식단·회복 유지, 운동 선택, 설정의 인증 미구현 문구, 너비 1200의 세로 레일에서 기록 이동을 확인했다. 브라우저가 UTC로 동작해 화면 오프셋은 `UTC+00:00`이었다. 서울 시간대 기기에서는 같은 UTC 시각이 `UTC+09:00`으로 보여야 한다.

## macOS

가상 환경 활성화는 `source .venv/bin/activate`다. iOS 빌드는 Xcode와 CocoaPods 또는 Swift Package 통합이 필요하다. 이 환경은 macOS가 아니어서 `flutter build ios`를 실행하지 않았다. 카메라 백엔드는 DirectShow가 아니라 OpenCV 기본값이다.

## 수동 확인 시나리오

자동 테스트 스위트는 두지 않았다. 바꿀 때마다 아래를 직접 보면 된다.

1. API를 끈 상태에서 앱 홈이 연결 실패를 말하고, 식단 저장은 되는지.
2. API를 켠 상태에서 푸시업 세션을 저장하고 기록 탭에 같은 횟수와 "직접 입력"이 보이는지.
3. 스쿼트도 같은 흐름인지. 자세 점수 문구가 새로 생기지 않았는지.
4. 열량에 글자를 넣고 식단 저장이 거절되는지. 비운 열량은 저장되고 "열량 미입력"인지.
5. 회복을 저장한 뒤 앱을 다시 열어도 남고, 서버 세션 목록에는 없는지.
6. `SIGMATE_APP_ENV=production`에서 API 임포트가 실패하는지.
7. 데모 `--self-check`가 0으로 끝나고, `--counter tcn`이 2로 끝나는지. `checkpoints/`에 파일이 생기지 않는지.
8. 카메라가 있을 때만, 프레임이 흔들리면 횟수가 늘지 않는지. 이때의 FPS는 그 실행의 측정값으로만 적는다.

## 하지 않은 검증

- Windows 11에서의 위 PowerShell 절차.
- `postgres:18.6` 컨테이너 기동.
- Android 패키지와 iOS 아카이브.
- 실제 웹캠 앞에서의 스켈레톤과 횟수.
- `import torch`와 CUDA 사용 가능 여부.
- 데이터셋 파일 다운로드와 학습.
