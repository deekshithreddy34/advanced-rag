from uuid import UUID

from sqlalchemy import select, func

from sqlalchemy.dialects.postgresql import (
    insert
)

from sqlalchemy.orm import Session

from app.models.document import Document

from app.models.document_index import (
    DocumentIndex
)

from app.pageindex.builder import (
    PageIndexBuilder
)

from app.schemas.document_index import (
    DocumentIndexCreate
)


class DocumentIndexService:

    @staticmethod
    def get_by_document(
        db: Session,
        document_id: UUID
    ) -> DocumentIndex | None:

        statement = select(
            DocumentIndex
        ).where(
            DocumentIndex.document_id
            == document_id
        )

        return db.scalar(statement)

    @staticmethod
    def build(
        db: Session,
        document: Document,
        data: DocumentIndexCreate
    ) -> DocumentIndex:

        document_id = document.id

        file_path = document.file_path

        filename = document.filename

        existing = (
            DocumentIndexService.get_by_document(
                db=db,

                document_id=document_id
            )
        )

        if existing and not data.force_rebuild:

            raise ValueError(
                "Document index already exists"
            )

        # Release read transaction before expensive
        # external LLM calls.
        db.rollback()

        # Step 1: Construct tree
        builder = PageIndexBuilder(
            pages_per_leaf=data.pages_per_leaf,

            branching_factor=data.branching_factor
        )

        tree = builder.build(
            file_path=file_path,

            filename=filename
        )

        # Step 2: Compute tree statistics
        total_nodes = len(
            tree.flatten()
        )

        tree_depth = tree.get_depth()

        values = {
            "document_id": document_id,

            "index_type": "pageindex",

            "tree": tree.model_dump(
                mode="json"
            ),

            "total_nodes": total_nodes,

            "tree_depth": tree_depth,

            "pages_per_leaf": data.pages_per_leaf,

            "branching_factor": (
                data.branching_factor
            )
        }

        # Step 3: Insert or update index atomically
        statement = insert(
            DocumentIndex
        ).values(**values)

        if data.force_rebuild:

            statement = (
                statement.on_conflict_do_update(
                    index_elements=[
                        DocumentIndex.document_id
                    ],

                    set_={
                        key: value

                        for key, value in values.items()

                        if key != "document_id"
                    } | {
                        "updated_at": func.now()
                    }
                )
            )

        else:

            statement = (
                statement.on_conflict_do_nothing(
                    index_elements=[
                        DocumentIndex.document_id
                    ]
                )
            )

        statement = statement.returning(
            DocumentIndex.id
        )

        try:

            index_id = db.scalar(statement)

            if index_id is None:

                raise ValueError(
                    "Document index already exists"
                )

            db.commit()

        except Exception:

            db.rollback()

            raise

        index = db.get(
            DocumentIndex,
            index_id,
            populate_existing=True
        )

        if index is None:

            raise RuntimeError(
                "Unable to load stored document index"
            )

        return index

    @staticmethod
    def delete(
        db: Session,
        index: DocumentIndex
    ) -> None:

        db.delete(index)

        db.commit()