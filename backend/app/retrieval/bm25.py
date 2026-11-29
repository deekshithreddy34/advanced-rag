import re

from uuid import UUID

import numpy as np

from rank_bm25 import BM25Okapi

from sqlalchemy import select, literal_column

from sqlalchemy.orm import Session

from app.core.config import settings

from app.models.chunk import Chunk

from app.models.document import (
    Document,
    DocumentStatus
)

from app.retrieval.semantic import RetrievalResult

from app.retrieval.bm25_cache import (
    BM25Entry,
    BM25Index,
    bm25_cache
)


def tokenize(text: str) -> list[str]:

    return re.findall(
        r"\b\w+(?:[-.]\w+)*\b",
        text.lower()
    )


class BM25Retriever:

    @staticmethod
    def get_corpus_signature(
        db: Session,
        knowledge_base_id: UUID
    ) -> tuple:

        statement = (
            select(
                Document.id,

                Document.total_chunks,

                literal_column(
                    "documents.xmin::text"
                ).label("row_version")
            )
            .where(
                Document.knowledge_base_id
                == knowledge_base_id,

                Document.status
                == DocumentStatus.COMPLETED
            )
            .order_by(Document.id)
        )

        rows = db.execute(statement).all()

        return tuple(
            (
                str(row.id),
                row.total_chunks,
                row.row_version
            )

            for row in rows
        )

    @staticmethod
    def build_index(
        db: Session,
        knowledge_base_id: UUID,
        signature: tuple
    ) -> BM25Index:

        statement = (
            select(Chunk, Document)

            .join(
                Document,
                Chunk.document_id == Document.id
            )

            .where(
                Document.knowledge_base_id
                == knowledge_base_id,

                Document.status
                == DocumentStatus.COMPLETED
            )

            .order_by(Chunk.id)
        )

        rows = db.execute(statement).all()

        entries = []

        tokenized_corpus = []

        for chunk, document in rows:

            searchable_content = (
                chunk.contextual_content
                or chunk.content
            )

            tokens = tokenize(
                searchable_content
            )

            if not tokens:

                continue

            entries.append(
                BM25Entry(
                    chunk_id=chunk.id,

                    document_id=document.id,

                    filename=document.filename,

                    content=chunk.content,

                    page_number=chunk.page_number,

                    chunk_index=chunk.chunk_index,

                    contextualized=bool(
                        chunk.contextual_content
                    ),

                    metadata=dict(
                        chunk.chunk_metadata or {}
                    )
                )
            )

            tokenized_corpus.append(tokens)

        if not tokenized_corpus:

            return BM25Index(
                signature=signature,

                entries=[],

                tokenized_corpus=[],

                index=None
            )

        index = BM25Okapi(
            tokenized_corpus,

            k1=1.5,

            b=0.75
        )

        return BM25Index(
            signature=signature,

            entries=entries,

            tokenized_corpus=tokenized_corpus,

            index=index
        )

    @staticmethod
    def get_index(
        db: Session,
        knowledge_base_id: UUID
    ) -> BM25Index:

        # Retry if the corpus changes during construction.
        for attempt in range(3):

            signature = (
                BM25Retriever.get_corpus_signature(
                    db,
                    knowledge_base_id
                )
            )

            def builder():

                return BM25Retriever.build_index(
                    db=db,

                    knowledge_base_id=knowledge_base_id,

                    signature=signature
                )

            if settings.BM25_CACHE_ENABLED:

                index = bm25_cache.get_or_build(
                    knowledge_base_id=knowledge_base_id,

                    signature=signature,

                    builder=builder
                )

            else:

                index = builder()

            current_signature = (
                BM25Retriever.get_corpus_signature(
                    db,
                    knowledge_base_id
                )
            )

            if index.signature == current_signature:

                return index

            bm25_cache.invalidate(
                knowledge_base_id
            )

        raise RuntimeError(
            "Document corpus changed repeatedly "
            "during BM25 index construction"
        )

    @staticmethod
    def search(
        db: Session,
        query: str,
        knowledge_base_id: UUID,
        top_k: int | None = None
    ) -> list[RetrievalResult]:

        if not query.strip():

            raise ValueError(
                "Query cannot be empty"
            )

        if top_k is None:

            top_k = settings.RETRIEVAL_TOP_K

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive"
            )

        tokenized_query = tokenize(query)

        if not tokenized_query:

            return []

        # Reuse an existing index whenever possible
        cached_index = BM25Retriever.get_index(
            db=db,

            knowledge_base_id=knowledge_base_id
        )

        if cached_index.index is None:

            return []

        scores = cached_index.index.get_scores(
            tokenized_query
        )

        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )

        query_terms = set(
            tokenized_query
        )

        results = []

        for index in ranked_indices:

            tokens = (
                cached_index.tokenized_corpus[index]
            )

            if not query_terms.intersection(tokens):

                continue

            entry = cached_index.entries[index]

            metadata = {
                **entry.metadata,

                "bm25_used_contextual_content": (
                    entry.contextualized
                )
            }

            results.append(
                RetrievalResult(
                    chunk_id=entry.chunk_id,

                    document_id=entry.document_id,

                    filename=entry.filename,

                    content=entry.content,

                    page_number=entry.page_number,

                    chunk_index=entry.chunk_index,

                    score=float(scores[index]),

                    metadata=metadata
                )
            )

            if len(results) >= top_k:

                break

        return results