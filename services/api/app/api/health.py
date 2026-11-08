"""Liveness and database readiness."""

import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import get_db

router = APIRouter(tags=["health"])
logger = logging.getLogger("sigmate.api.health")


@router.get("/health")
def health(db: Session = Depends(get_db)) -> JSONResponse:
    settings = get_settings()
    try:
        db.execute(text("SELECT 1"))
        database = "ok"
        status = "ok"
        code = 200
    except SQLAlchemyError:
        logger.exception("database health check failed")
        database = "unavailable"
        status = "degraded"
        code = 503
    return JSONResponse(
        status_code=code,
        content={
            "status": status,
            "service": "sigmate-api",
            "environment": settings.app_env,
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "database": database,
            "authentication": "not_implemented",
        },
    )
