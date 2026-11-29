from datetime import datetime
from uuid import UUID
from typing import Literal
from pydantic import BaseModel, ConfigDict

from app.models.document import DocumentStatus


class DocumentResponse(BaseModel):

    id: UUID

    knowledge_base_id: UUID

    filename: str

    file_type: str

    file_size: int

    status: DocumentStatus

    total_chunks: int

    error_message: str | None

    created_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )

class DocumentProcessRequest(BaseModel):

    strategy: Literal["fixed", "recursive"] = "recursive"