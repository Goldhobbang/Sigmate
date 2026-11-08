"""Create and read exercise session logs."""

import logging
import uuid

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import AppError
from app.db.session import get_db
from app.models.exercise_session import ExerciseSession
from app.schemas.exercise_session import ExerciseType, SessionCreate, SessionRead

router = APIRouter(prefix="/exercise-sessions", tags=["exercise-sessions"])
logger = logging.getLogger("sigmate.api.sessions")


@router.post("", response_model=SessionRead, status_code=201)
def create_session(payload: SessionCreate, db: Session = Depends(get_db)) -> ExerciseSession:
    row = ExerciseSession(
        exercise=payload.exercise.value,
        started_at=payload.started_at,
        ended_at=payload.ended_at,
        repetition_count=payload.repetition_count,
        repetition_count_source=payload.repetition_count_source.value,
        notes=payload.notes,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    logger.info("stored session id=%s exercise=%s source=%s", row.id, row.exercise, row.repetition_count_source)
    return row


@router.get("", response_model=list[SessionRead])
def list_sessions(
    db: Session = Depends(get_db),
    exercise: ExerciseType | None = None,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[ExerciseSession]:
    statement = select(ExerciseSession).order_by(
        ExerciseSession.started_at.desc(),
        ExerciseSession.created_at.desc(),
    )
    if exercise is not None:
        statement = statement.where(ExerciseSession.exercise == exercise.value)
    statement = statement.offset(offset).limit(limit)
    return list(db.scalars(statement))


@router.get("/{session_id}", response_model=SessionRead)
def get_session(session_id: uuid.UUID, db: Session = Depends(get_db)) -> ExerciseSession:
    row = db.get(ExerciseSession, session_id)
    if row is None:
        raise AppError(404, "not_found", "운동 세션을 찾을 수 없습니다.")
    return row
