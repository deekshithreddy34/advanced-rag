from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    String,
    Integer,
    ForeignKey,
    DateTime,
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


class DocumentIndex(Base):

    __tablename__ = "document_indexes"

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),

        primary_key=True,

        default=uuid4
    )

    document_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),

        ForeignKey(
            "documents.id",
            ondelete="CASCADE"
        ),

        nullable=False,

        unique=True
    )

    index_type: Mapped[str] = mapped_column(
        String(50),

        default="pageindex",

        nullable=False
    )

    tree: Mapped[dict] = mapped_column(
        JSONB,

        nullable=False
    )

    total_nodes: Mapped[int] = mapped_column(
        Integer,

        default=0
    )

    tree_depth: Mapped[int] = mapped_column(
        Integer,

        default=0
    )

    pages_per_leaf: Mapped[int] = mapped_column(
        Integer,

        default=2
    )

    branching_factor: Mapped[int] = mapped_column(
        Integer,

        default=4
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),

        server_default=func.now()
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),

        server_default=func.now(),

        onupdate=func.now()
    )