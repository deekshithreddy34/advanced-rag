from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    String,
    Text,
    Float,
    ForeignKey,
    DateTime,
    UniqueConstraint,
    func
)

from sqlalchemy.dialects.postgresql import (
    UUID as PG_UUID,
    JSONB
)

from sqlalchemy.orm import (
    Mapped,
    mapped_column
)

from app.db.base import Base


class EvaluationResult(Base):

    __tablename__ = "evaluation_results"

    __table_args__ = (
        UniqueConstraint(
            "run_id",
            "question_id",
            "strategy",
            name="uq_evaluation_run_question_strategy"
        ),
    )

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid4
    )

    run_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey(
            "evaluation_runs.id",
            ondelete="CASCADE"
        ),
        nullable=False,
        index=True
    )

    question_id: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    strategy: Mapped[str] = mapped_column(
        String(50),
        nullable=False
    )

    actual_strategy: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True
    )

    status: Mapped[str] = mapped_column(
        String(30),
        nullable=False
    )

    question: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    answer: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    retrieval_metrics: Mapped[dict] = mapped_column(
        JSONB,
        default=dict
    )

    answer_metrics: Mapped[dict] = mapped_column(
        JSONB,
        default=dict
    )

    evidence: Mapped[list] = mapped_column(
        JSONB,
        default=list
    )

    diagnostics: Mapped[dict] = mapped_column(
        JSONB,
        default=dict
    )

    latency_ms: Mapped[float] = mapped_column(
        Float,
        default=0.0
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now()
    )