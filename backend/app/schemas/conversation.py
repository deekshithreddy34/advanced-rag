from datetime import datetime
from uuid import UUID

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator
)

from app.schemas.chat import (
    ChatRequest,
    ChatResponse
)


class ConversationCreate(BaseModel):

    title: str = Field(
        default="New Conversation",
        min_length=1,
        max_length=255
    )

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError("Title cannot be empty")

        return value


class ConversationUpdate(BaseModel):

    title: str = Field(
        min_length=1,
        max_length=255
    )

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError("Title cannot be empty")

        return value


class ConversationResponse(BaseModel):

    id: UUID

    knowledge_base_id: UUID

    title: str

    created_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )


class MessageResponse(BaseModel):

    id: UUID

    conversation_id: UUID

    role: str

    content: str

    sources: list[dict] = Field(
        default_factory=list
    )

    retrieval_metadata: dict = Field(
        default_factory=dict
    )

    created_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )


class ConversationDetailResponse(
    ConversationResponse
):

    messages: list[MessageResponse]


class ConversationChatRequest(ChatRequest):

    use_conversation_history: bool = True

    history_limit: int = Field(
        default=12,
        ge=1,
        le=50
    )


class ConversationChatResponse(BaseModel):

    conversation_id: UUID

    user_message_id: UUID

    assistant_message_id: UUID

    original_question: str

    standalone_query: str

    history_messages_used: int

    response: ChatResponse