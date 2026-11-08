"""Exercise session contracts. The server stores client-declared counts and does not infer them."""

from datetime import datetime, timezone
from enum import Enum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ExerciseType(str, Enum):
    push_up = "push_up"
    squat = "squat"


class RepetitionSource(str, Enum):
    manual = "manual"
    rule_based = "rule_based"
    tcn = "tcn"


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError("시간대 오프셋이 있는 ISO 8601 시각이어야 합니다.")
    return value.astimezone(timezone.utc)


class SessionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exercise: ExerciseType
    started_at: datetime
    ended_at: datetime | None = None
    repetition_count: int | None = Field(default=None, le=10000)
    repetition_count_source: RepetitionSource = Field(
        description=(
            "클라이언트가 선언한 횟수 출처입니다. 서버는 자세를 추정하거나 "
            "이 출처를 검증하지 않습니다."
        )
    )
    notes: str | None = None

    @field_validator("started_at", "ended_at")
    @classmethod
    def timezone_required(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return _as_utc(value)

    @field_validator("repetition_count")
    @classmethod
    def non_negative(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError("repetition_count는 0 이상이어야 합니다.")
        return value

    @field_validator("notes")
    @classmethod
    def trim_notes(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if len(cleaned) > 2000:
            raise ValueError("메모는 2000자를 넘을 수 없습니다.")
        return cleaned

    @model_validator(mode="after")
    def time_order(self) -> "SessionCreate":
        if self.ended_at is not None and self.ended_at < self.started_at:
            raise ValueError("ended_at은 started_at보다 빠를 수 없습니다.")
        return self


class SessionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    exercise: ExerciseType
    started_at: datetime
    ended_at: datetime | None
    repetition_count: int | None
    repetition_count_source: RepetitionSource
    notes: str | None
    created_at: datetime
