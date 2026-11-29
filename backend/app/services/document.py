from pathlib import Path
from uuid import UUID

from fastapi import UploadFile

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import (
    Document,
    DocumentStatus
)

from app.ingestion.storage import FileStorage


class DocumentService:

    @staticmethod
    def upload(
        db: Session,
        knowledge_base_id: UUID,
        file: UploadFile
    ) -> Document:

        file_path, file_size = FileStorage.save(
            file=file,
            knowledge_base_id=knowledge_base_id
        )

        document = Document(
            knowledge_base_id=knowledge_base_id,
            filename=file.filename or "document.pdf",
            file_path=file_path,
            file_type="application/pdf",
            file_size=file_size,
            status=DocumentStatus.PENDING,
            total_chunks=0
        )

        try:
            db.add(document)
            db.commit()

        except Exception:
            db.rollback()

            Path(file_path).unlink(
                missing_ok=True
            )

            raise

        db.refresh(document)

        return document

    @staticmethod
    def get_all(
        db: Session,
        knowledge_base_id: UUID
    ) -> list[Document]:

        statement = (
            select(Document)
            .where(
                Document.knowledge_base_id
                == knowledge_base_id
            )
            .order_by(Document.created_at.desc())
        )

        return list(
            db.scalars(statement).all()
        )

    @staticmethod
    def get_by_id(
        db: Session,
        knowledge_base_id: UUID,
        document_id: UUID
    ) -> Document | None:

        statement = select(Document).where(
            Document.id == document_id,
            Document.knowledge_base_id
            == knowledge_base_id
        )

        return db.scalar(statement)