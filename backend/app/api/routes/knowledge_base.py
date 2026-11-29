from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.session import get_db

from app.schemas.knowledge_base import (
    KnowledgeBaseCreate,
    KnowledgeBaseUpdate,
    KnowledgeBaseResponse
)

from app.services.knowledge_base import KnowledgeBaseService


router = APIRouter(
    prefix="/knowledge-bases",
    tags=["Knowledge Bases"]
)


# Temporary development user
DEV_USER_ID = UUID(
    "11111111-1111-4111-8111-111111111111"
)


@router.post(
    "",
    response_model=KnowledgeBaseResponse,
    status_code=201
)
def create_knowledge_base(
    data: KnowledgeBaseCreate,
    db: Session = Depends(get_db)
):
    return KnowledgeBaseService.create(
        db=db,
        user_id=DEV_USER_ID,
        data=data
    )


@router.get(
    "",
    response_model=list[KnowledgeBaseResponse]
)
def get_knowledge_bases(
    db: Session = Depends(get_db)
):
    return KnowledgeBaseService.get_all(
        db=db,
        user_id=DEV_USER_ID
    )


@router.get(
    "/{knowledge_base_id}",
    response_model=KnowledgeBaseResponse
)
def get_knowledge_base(
    knowledge_base_id: UUID,
    db: Session = Depends(get_db)
):
    knowledge_base = KnowledgeBaseService.get_by_id(
        db=db,
        knowledge_base_id=knowledge_base_id,
        user_id=DEV_USER_ID
    )

    if knowledge_base is None:
        raise HTTPException(
            status_code=404,
            detail="Knowledge base not found"
        )

    return knowledge_base


@router.patch(
    "/{knowledge_base_id}",
    response_model=KnowledgeBaseResponse
)
def update_knowledge_base(
    knowledge_base_id: UUID,
    data: KnowledgeBaseUpdate,
    db: Session = Depends(get_db)
):
    knowledge_base = KnowledgeBaseService.get_by_id(
        db=db,
        knowledge_base_id=knowledge_base_id,
        user_id=DEV_USER_ID
    )

    if knowledge_base is None:
        raise HTTPException(
            status_code=404,
            detail="Knowledge base not found"
        )

    try:
        return KnowledgeBaseService.update(
            db=db,
            knowledge_base=knowledge_base,
            data=data
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc