from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Response,
    status
)

from sqlalchemy.orm import Session

from app.db.session import get_db

from app.api.routes.document import (
    verify_knowledge_base
)

from app.services.document import (
    DocumentService
)

from app.services.document_index import (
    DocumentIndexService
)

from app.schemas.document_index import (
    DocumentIndexCreate,
    DocumentIndexResponse
)

from app.llm.client import LLMError


router = APIRouter(
    prefix=(
        "/knowledge-bases/"
        "{knowledge_base_id}/documents/"
        "{document_id}/pageindex"
    ),

    tags=["PageIndex"]
)


def verify_document(
    db: Session,
    knowledge_base_id: UUID,
    document_id: UUID
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    document = DocumentService.get_by_id(
        db=db,

        knowledge_base_id=knowledge_base_id,

        document_id=document_id
    )

    if document is None:

        raise HTTPException(
            status_code=404,

            detail="Document not found"
        )

    return document


@router.post(
    "",
    response_model=DocumentIndexResponse
)
def build_document_index(
    knowledge_base_id: UUID,

    document_id: UUID,

    data: DocumentIndexCreate,

    db: Session = Depends(get_db)
):

    document = verify_document(
        db,

        knowledge_base_id,

        document_id
    )

    try:

        return DocumentIndexService.build(
            db=db,

            document=document,

            data=data
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,

            detail=str(exc)
        ) from exc

    except LLMError as exc:

        raise HTTPException(
            status_code=502,

            detail=str(exc)
        ) from exc


@router.get(
    "",
    response_model=DocumentIndexResponse
)
def get_document_index(
    knowledge_base_id: UUID,

    document_id: UUID,

    db: Session = Depends(get_db)
):

    verify_document(
        db,

        knowledge_base_id,

        document_id
    )

    index = (
        DocumentIndexService.get_by_document(
            db=db,

            document_id=document_id
        )
    )

    if index is None:

        raise HTTPException(
            status_code=404,

            detail="Document index not found"
        )

    return index


@router.delete(
    "",
    status_code=status.HTTP_204_NO_CONTENT
)
def delete_document_index(
    knowledge_base_id: UUID,

    document_id: UUID,

    db: Session = Depends(get_db)
):

    verify_document(
        db,

        knowledge_base_id,

        document_id
    )

    index = (
        DocumentIndexService.get_by_document(
            db=db,

            document_id=document_id
        )
    )

    if index is None:

        raise HTTPException(
            status_code=404,

            detail="Document index not found"
        )

    DocumentIndexService.delete(
        db=db,

        index=index
    )

    return Response(
        status_code=status.HTTP_204_NO_CONTENT
    )