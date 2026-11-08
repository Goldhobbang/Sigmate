"""Stored exercise sessions. Timestamps are timezone-aware UTC."""

import uuid
from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, Integer, String, Text, Uuid, text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class ExerciseSession(Base):
    __tablename__ = "exercise_sessions"
    __table_args__ = (
        CheckConstraint(
            "exercise IN ('push_up', 'squat')",
            name="ck_exercise_sessions_exercise",
        ),
        CheckConstraint(
            "repetition_count IS NULL OR repetition_count >= 0",
            name="ck_exercise_sessions_reps_nonnegative",
        ),
        CheckConstraint(
            "repetition_count_source IN ('manual', 'rule_based', 'tcn')",
            name="ck_exercise_sessions_rep_source",
        ),
        CheckConstraint(
            "ended_at IS NULL OR ended_at >= started_at",
            name="ck_exercise_sessions_time_order",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    exercise: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    repetition_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    repetition_count_source: Mapped[str] = mapped_column(String(32), nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("now()"),
    )
