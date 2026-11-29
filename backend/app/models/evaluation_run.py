from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    String,
    ForeignKey,
    DateTime,
    Text,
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


class EvaluationRun(Base):

    __tablename__ = "evaluation_runs"

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid4
    )

    dataset_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey(
            "evaluation_datasets.id",
            ondelete="CASCADE"
        ),
        nullable=False,
        index=True
    )

    status: Mapped[str] = mapped_column(
        String(30),
        default="pending",
        nullable=False
    )

    configuration: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False
    )

    dataset_snapshot: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False
    )

    summary: Mapped[dict] = mapped_column(
        JSONB,
        default=dict
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now()
    )

    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True
    )