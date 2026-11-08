# Sigmate API

개발용 FastAPI 서비스입니다. 운동 세션의 저장과 조회, 상태 확인만 제공합니다. JWT 인증은 구현되어 있지 않으며 `SIGMATE_APP_ENV`가 `development`가 아니면 프로세스가 시작되지 않습니다.

실행 절차는 저장소 루트의 `docs/development.md`를 따릅니다. 시각은 PostgreSQL `timestamptz`에 UTC로 저장합니다. 반복 횟수의 출처는 클라이언트가 보낸 값이며, 서버는 자세를 계산하거나 그 출처를 검증하지 않습니다.
