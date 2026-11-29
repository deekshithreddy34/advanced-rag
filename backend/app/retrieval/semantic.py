from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings

from app.models.chunk import Chunk
from app.models.document import (
    Document,
    DocumentStatus
)

from app.ingestion.embeddings import EmbeddingEngine

from app.vectorstore.chroma import ChromaVectorStore


@dataclass
class RetrievalResult:

    chunk_id: UUID
    document_id: UUID
    filename: str
    content: str
    page_number: int | None
    chunk_index: int
    score: float
    metadata: dict


class SemanticRetriever:

    @staticmethod
    def search(
        db: Session,
        query: str,
        knowledge_base_id: UUID,
        top_k: int | None = None
    ) -> list[RetrievalResult]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k is None:
            top_k = settings.RETRIEVAL_TOP_K

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        # Step 1: Generate query embedding
        query_embedding = EmbeddingEngine.embed_query(
            query
        )

        # Step 2: Retrieve candidate vectors
        vector_results = ChromaVectorStore.search(
            query_embedding=query_embedding,
            knowledge_base_id=knowledge_base_id,
            top_k=top_k * 2
        )

        if not vector_results:
            return []

        # Step 3: Collect vector IDs
        embedding_ids = [
            result["id"]
            for result in vector_results
        ]

        # Step 4: Validate chunks in PostgreSQL
        statement = (
            select(Chunk, Document)

            .join(
                Document,
                Chunk.document_id == Document.id
            )

            .where(
                Chunk.embedding_id.in_(embedding_ids),

                Document.knowledge_base_id
                == knowledge_base_id,

                Document.status
                == DocumentStatus.COMPLETED
            )
        )

        rows = db.execute(statement).all()

        # Step 5: Build lookup dictionary
        chunk_lookup = {
            chunk.embedding_id: (chunk, document)

            for chunk, document in rows
        }

        # Step 6: Construct ranked results
        results = []

        for vector_result in vector_results:

            embedding_id = vector_result["id"]

            if embedding_id not in chunk_lookup:
                continue

            chunk, document = chunk_lookup[
                embedding_id
            ]

            results.append(
                RetrievalResult(
                    chunk_id=chunk.id,
                    document_id=document.id,
                    filename=document.filename,
                    content=chunk.content,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    score=vector_result["similarity"],
                    metadata=chunk.chunk_metadata
                )
            )

        # Step 7: Sort by descending similarity
        results.sort(
            key=lambda result: result.score,
            reverse=True
        )

        return results[:top_k]