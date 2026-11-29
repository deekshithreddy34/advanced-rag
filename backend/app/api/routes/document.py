from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    UploadFile,
    File
)

from sqlalchemy.orm import Session

from app.db.session import get_db

from app.schemas.document import DocumentResponse
from app.ingestion.pipeline import IngestionPipeline

from app.schemas.document import DocumentProcessRequest
from app.services.document import DocumentService

from app.services.knowledge_base import (
    KnowledgeBaseService
)


router = APIRouter(
    prefix="/knowledge-bases/{knowledge_base_id}/documents",
    tags=["Documents"]
)


DEV_USER_ID = UUID(
    "11111111-1111-4111-8111-111111111111"
)


def verify_knowledge_base(
    db: Session,
    knowledge_base_id: UUID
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


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=201
)
def upload_document(
    knowledge_base_id: UUID,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    try:
        return DocumentService.upload(
            db=db,
            knowledge_base_id=knowledge_base_id,
            file=file
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc


@router.get(
    "",
    response_model=list[DocumentResponse]
)
def get_documents(
    knowledge_base_id: UUID,
    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    return DocumentService.get_all(
        db=db,
        knowledge_base_id=knowledge_base_id
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse
)
def get_document(
    knowledge_base_id: UUID,
    document_id: UUID,
    db: Session = Depends(get_db)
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
    "/{document_id}/process",
    response_model=DocumentResponse
)
def process_document(
    knowledge_base_id: UUID,
    document_id: UUID,
    data: DocumentProcessRequest,
    db: Session = Depends(get_db)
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

    try:

        return IngestionPipeline.process(
            db=db,
            document_id=document_id,
            strategy=data.strategy
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail="Document processing failed"
        ) from exc