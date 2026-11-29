import logging

from uuid import UUID

from sqlalchemy import select, delete
from sqlalchemy.orm import Session

from app.models.document import (
    Document,
    DocumentStatus
)

from app.models.chunk import Chunk

from app.ingestion.loaders import PDFLoader

from app.ingestion.chunking import ChunkingEngine

from app.ingestion.embeddings import EmbeddingEngine

from app.ingestion.contextualizer import Contextualizer

from app.vectorstore.chroma import ChromaVectorStore


logger = logging.getLogger(__name__)


class IngestionPipeline:

    @staticmethod
    def process(
        db: Session,
        document_id: UUID,
        strategy: str = "recursive",
        force_reindex: bool = False
    ) -> Document:

        # Step 1: Validate strategy
        if strategy not in {"fixed", "recursive"}:

            raise ValueError(
                "Invalid chunking strategy"
            )

        # Step 2: Lock document row
        statement = (
            select(Document)

            .where(Document.id == document_id)

            .with_for_update()

            .execution_options(
                populate_existing=True
            )
        )

        document = db.scalar(statement)

        if document is None:

            raise ValueError(
                "Document not found"
            )

        if document.status == DocumentStatus.PROCESSING:

            raise ValueError(
                "Document is already processing"
            )

        if (
            document.status == DocumentStatus.COMPLETED
            and not force_reindex
        ):

            raise ValueError(
                "Document is already indexed"
            )

        document.status = DocumentStatus.PROCESSING

        document.error_message = None

        db.commit()

        vectors_modified = False

        try:

            # Step 3: Extract PDF text
            pages = PDFLoader.load(
                document.file_path
            )

            logger.info(
                "Extracted %s pages from document %s",
                len(pages),
                document_id
            )

            # Step 4: Generate text chunks
            text_chunks = ChunkingEngine.process(
                pages=pages,
                strategy=strategy
            )

            if not text_chunks:

                raise ValueError(
                    "No chunks generated"
                )

            chunk_records = []

            embedding_texts = []

            contextualized_count = 0

            # Step 5: Contextual enrichment
            for text_chunk in text_chunks:

                enriched_chunk = Contextualizer.enrich(
                    pages=pages,

                    chunk=text_chunk,

                    filename=document.filename
                )

                if enriched_chunk.enriched:

                    contextualized_count += 1

                chunk = Chunk(
                    document_id=document.id,

                    content=(
                        enriched_chunk.original_content
                    ),

                    contextual_content=(
                        enriched_chunk.contextual_content
                        if enriched_chunk.enriched
                        else None
                    ),

                    chunk_index=text_chunk.chunk_index,

                    page_number=text_chunk.page_number,

                    chunk_metadata={
                        "word_count": (
                            text_chunk.word_count
                        ),

                        "chunking_strategy": strategy,

                        "contextualized": (
                            enriched_chunk.enriched
                        ),

                        "context_prefix": (
                            enriched_chunk.context_prefix
                        )
                    }
                )

                chunk_records.append(chunk)

                embedding_texts.append(
                    enriched_chunk.contextual_content
                )

            logger.info(
                "Contextualized %s/%s chunks "
                "for document %s",

                contextualized_count,

                len(chunk_records),

                document_id
            )

            # Step 6: Generate embeddings
            embeddings = EmbeddingEngine.embed_documents(
                embedding_texts
            )

            if len(embeddings) != len(chunk_records):

                raise RuntimeError(
                    "Embedding count does not match "
                    "chunk count"
                )

            # Step 7: Delete existing PostgreSQL chunks
            db.execute(
                delete(Chunk).where(
                    Chunk.document_id == document.id
                )
            )

            db.add_all(chunk_records)

            db.flush()

            # Step 8: Prepare vector metadata
            ids = []

            metadatas = []

            for chunk in chunk_records:

                embedding_id = str(chunk.id)

                chunk.embedding_id = embedding_id

                ids.append(embedding_id)

                metadatas.append({
                    "document_id": str(
                        document.id
                    ),

                    "knowledge_base_id": str(
                        document.knowledge_base_id
                    ),

                    "chunk_index": chunk.chunk_index,

                    "page_number": chunk.page_number,

                    "filename": document.filename,

                    "chunking_strategy": strategy,

                    "contextualized": bool(
                        chunk.chunk_metadata.get(
                            "contextualized",
                            False
                        )
                    )
                })

            # Step 9: Replace existing ChromaDB vectors
            vectors_modified = True

            ChromaVectorStore.delete_document(
                document.id
            )

            # Step 10: Store contextual embeddings
            ChromaVectorStore.upsert(
                ids=ids,

                embeddings=embeddings,

                documents=embedding_texts,

                metadatas=metadatas
            )

            # Step 11: Complete ingestion
            document.total_chunks = len(
                chunk_records
            )

            document.status = DocumentStatus.COMPLETED

            document.error_message = None

            db.commit()

            logger.info(
                "Document ingestion completed: %s",

                document_id
            )

        except Exception:

            db.rollback()

            logger.exception(
                "Document ingestion failed: %s",

                document_id
            )

            # Only clean vectors if we attempted
            # to modify the vector database.
            if vectors_modified:

                try:

                    ChromaVectorStore.delete_document(
                        document_id
                    )

                except Exception:

                    logger.exception(
                        "Vector cleanup failed for %s",

                        document_id
                    )

            document.status = DocumentStatus.FAILED

            document.error_message = (
                "Document ingestion failed. "
                "Check server logs for details."
            )

            db.commit()

            raise

        db.refresh(document)

        return document