from uuid import UUID
from datetime import datetime, timezone

from sqlalchemy import select, delete

from sqlalchemy.orm import Session

from app.models.conversation import Conversation

from app.models.message import (
    Message,
    MessageRole
)

from app.schemas.conversation import (
    ConversationCreate,
    ConversationUpdate
)


class ConversationService:

    @staticmethod
    def create(
        db: Session,
        knowledge_base_id: UUID,
        data: ConversationCreate
    ) -> Conversation:

        conversation = Conversation(
            knowledge_base_id=knowledge_base_id,
            title=data.title
        )

        db.add(conversation)

        db.commit()

        db.refresh(conversation)

        return conversation

    @staticmethod
    def get_all(
        db: Session,
        knowledge_base_id: UUID,
        limit: int = 50,
        offset: int = 0
    ) -> list[Conversation]:

        statement = (
            select(Conversation)

            .where(
                Conversation.knowledge_base_id
                == knowledge_base_id
            )

            .order_by(
                Conversation.created_at.desc(),
                Conversation.id.desc()
            )

            .limit(limit)

            .offset(offset)
        )

        return list(
            db.scalars(statement).all()
        )

    @staticmethod
    def get_by_id(
        db: Session,
        knowledge_base_id: UUID,
        conversation_id: UUID,
        for_update: bool = False
    ) -> Conversation | None:

        statement = (
            select(Conversation)

            .where(
                Conversation.id == conversation_id,

                Conversation.knowledge_base_id
                == knowledge_base_id
            )
        )

        if for_update:

            statement = (
                statement.with_for_update()

                .execution_options(
                    populate_existing=True
                )
            )

        return db.scalar(statement)

    @staticmethod
    def update(
        db: Session,
        conversation: Conversation,
        data: ConversationUpdate
    ) -> Conversation:

        conversation.title = data.title

        db.commit()

        db.refresh(conversation)

        return conversation

    @staticmethod
    def delete(
        db: Session,
        conversation: Conversation
    ) -> None:

        db.execute(
            delete(Message).where(
                Message.conversation_id
                == conversation.id
            )
        )

        db.delete(conversation)

        db.commit()

    @staticmethod
    def get_messages(
        db: Session,
        conversation_id: UUID,
        limit: int = 100,
        offset: int = 0
    ) -> list[Message]:

        statement = (
            select(Message)

            .where(
                Message.conversation_id
                == conversation_id
            )

            .order_by(
                Message.created_at.asc(),
                Message.id.asc()
            )

            .limit(limit)

            .offset(offset)
        )

        return list(
            db.scalars(statement).all()
        )

    @staticmethod
    def get_recent_messages(
        db: Session,
        conversation_id: UUID,
        limit: int = 12
    ) -> list[Message]:

        statement = (
            select(Message)

            .where(
                Message.conversation_id
                == conversation_id,

                Message.role.in_([
                    MessageRole.USER,
                    MessageRole.ASSISTANT
                ])
            )

            .order_by(
                Message.created_at.desc(),
                Message.id.desc()
            )

            .limit(limit)
        )

        messages = list(
            db.scalars(statement).all()
        )

        messages.reverse()

        return messages

    @staticmethod
    def add_message(
        db: Session,
        conversation_id: UUID,
        role: MessageRole,
        content: str,
        sources: list[dict] | None = None,
        retrieval_metadata: dict | None = None
    ) -> Message:

        message = Message(
            conversation_id=conversation_id,

            role=role,

            content=content,

            sources=(
                sources
                if sources is not None
                else []
            ),

            retrieval_metadata=(
                retrieval_metadata
                if retrieval_metadata is not None
                else {}
            ),

            created_at=datetime.now(timezone.utc)
        )

        db.add(message)

        db.flush()

        return message