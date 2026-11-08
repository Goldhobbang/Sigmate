"""Authentication boundary. This route is intentionally unimplemented."""

from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/token")
def issue_token() -> JSONResponse:
    return JSONResponse(
        status_code=501,
        content={
            "error": {
                "code": "auth_not_implemented",
                "message": (
                    "JWT 인증은 구현되지 않았습니다. "
                    "개발 서버의 운동 기록 API는 인증 없이 열려 있습니다."
                ),
            }
        },
    )
