from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field, ConfigDict


class KnowledgeBaseCreate(BaseModel):

    name: str = Field(
        min_length=1,
        max_length=255
    )

    description: str | None = None


class KnowledgeBaseUpdate(BaseModel):

    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=255
    )

    description: str | None = None


class KnowledgeBaseResponse(BaseModel):

    id: UUID
    user_id: UUID
    name: str
    description: str | None
    created_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )
    