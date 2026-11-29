from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from sqlalchemy.orm import Session

from app.db.session import get_db

from app.api.routes.document_index import (
    verify_document
)

from app.services.document_index import (
    DocumentIndexService
)

from app.llm.client import LLMError

from app.pageindex.pipeline import (
    PageIndexPipeline
)

from app.schemas.pageindex import (
    PageIndexSearchRequest,
    PageIndexSearchResponse,
    PageIndexChatResponse
)


router = APIRouter(
    prefix=(
        "/knowledge-bases/"
        "{knowledge_base_id}/documents/"
        "{document_id}/pageindex"
    ),

    tags=["PageIndex"]
)


def load_document_and_index(
    db: Session,
    knowledge_base_id: UUID,
    document_id: UUID
):

    document = verify_document(
        db=db,

        knowledge_base_id=knowledge_base_id,

        document_id=document_id
    )

    index = DocumentIndexService.get_by_document(
        db=db,

        document_id=document_id
    )

    if index is None:

        raise HTTPException(
            status_code=404,

            detail=(
                "Document index not found. "
                "Build the PageIndex tree first."
            )
        )

    # Detach loaded objects and release the database
    # transaction before external LLM requests.
    db.expunge(document)

    db.expunge(index)

    db.rollback()

    return document, index


@router.post(
    "/search",
    response_model=PageIndexSearchResponse
)
def pageindex_search(
    knowledge_base_id: UUID,

    document_id: UUID,

    data: PageIndexSearchRequest,

    db: Session = Depends(get_db)
):

    document, index = load_document_and_index(
        db=db,

        knowledge_base_id=knowledge_base_id,

        document_id=document_id
    )

    try:

        return PageIndexPipeline.search(
            document=document,

            index=index,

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


@router.post(
    "/chat",
    response_model=PageIndexChatResponse
)
def pageindex_chat(
    knowledge_base_id: UUID,

    document_id: UUID,

    data: PageIndexSearchRequest,

    db: Session = Depends(get_db)
):

    document, index = load_document_and_index(
        db=db,

        knowledge_base_id=knowledge_base_id,

        document_id=document_id
    )

    try:

        return PageIndexPipeline.answer(
            document=document,

            index=index,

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