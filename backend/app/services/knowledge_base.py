from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.knowledge_base import KnowledgeBase

from app.schemas.knowledge_base import (
    KnowledgeBaseCreate,
    KnowledgeBaseUpdate
)


class KnowledgeBaseService:

    @staticmethod
    def create(
        db: Session,
        user_id: UUID,
        data: KnowledgeBaseCreate
    ) -> KnowledgeBase:

        knowledge_base = KnowledgeBase(
            user_id=user_id,
            name=data.name,
            description=data.description
        )

        db.add(knowledge_base)
        db.commit()
        db.refresh(knowledge_base)

        return knowledge_base

    @staticmethod
    def get_all(
        db: Session,
        user_id: UUID
    ) -> list[KnowledgeBase]:

        statement = (
            select(KnowledgeBase)
            .where(KnowledgeBase.user_id == user_id)
            .order_by(KnowledgeBase.created_at.desc())
        )

        return list(db.scalars(statement).all())

    @staticmethod
    def get_by_id(
        db: Session,
        knowledge_base_id: UUID,
        user_id: UUID
    ) -> KnowledgeBase | None:

        statement = select(KnowledgeBase).where(
            KnowledgeBase.id == knowledge_base_id,
            KnowledgeBase.user_id == user_id
        )

        return db.scalar(statement)

    @staticmethod
    def update(
        db: Session,
        knowledge_base: KnowledgeBase,
        data: KnowledgeBaseUpdate
    ) -> KnowledgeBase:

        updates = data.model_dump(exclude_unset=True)

        if "name" in updates and updates["name"] is None:
            raise ValueError("Name cannot be null")

        for field, value in updates.items():
            setattr(knowledge_base, field, value)

        db.commit()
        db.refresh(knowledge_base)

        return knowledge_base