"""create exercise sessions

Revision ID: 20261108_0001
Revises:
Create Date: 2026-11-08
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261108_0001"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "exercise_sessions",
        sa.Column("id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("exercise", sa.String(length=32), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("repetition_count", sa.Integer(), nullable=True),
        sa.Column("repetition_count_source", sa.String(length=32), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint(
            "exercise IN ('push_up', 'squat')",
            name="ck_exercise_sessions_exercise",
        ),
        sa.CheckConstraint(
            "repetition_count IS NULL OR repetition_count >= 0",
            name="ck_exercise_sessions_reps_nonnegative",
        ),
        sa.CheckConstraint(
            "repetition_count_source IN ('manual', 'rule_based', 'tcn')",
            name="ck_exercise_sessions_rep_source",
        ),
        sa.CheckConstraint(
            "ended_at IS NULL OR ended_at >= started_at",
            name="ck_exercise_sessions_time_order",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_exercise_sessions_exercise", "exercise_sessions", ["exercise"])
    op.create_index("ix_exercise_sessions_started_at", "exercise_sessions", ["started_at"])


def downgrade() -> None:
    op.drop_index("ix_exercise_sessions_started_at", table_name="exercise_sessions")
    op.drop_index("ix_exercise_sessions_exercise", table_name="exercise_sessions")
    op.drop_table("exercise_sessions")
