from uuid import UUID

from sqlalchemy.orm import Session

from app.core.config import settings

from app.retrieval.semantic import (
    SemanticRetriever,
    RetrievalResult
)

from app.retrieval.bm25 import BM25Retriever

from app.retrieval.fusion import (
    ReciprocalRankFusion
)


class HybridRetriever:

    @staticmethod
    def search(
        db: Session,
        query: str,
        knowledge_base_id: UUID,
        top_k: int | None = None,
        candidate_k: int | None = None,
        rrf_k: int = 60
    ) -> list[RetrievalResult]:

        # Step 1: Validate parameters
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k is None:
            top_k = settings.RETRIEVAL_TOP_K

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if candidate_k is None:

            candidate_k = max(
                top_k * 2,
                20
            )

        if candidate_k < top_k:
            raise ValueError(
                "candidate_k must be at least top_k"
            )

        if rrf_k <= 0:
            raise ValueError(
                "rrf_k must be positive"
            )

        # Step 2: Perform semantic search
        semantic_results = SemanticRetriever.search(
            db=db,
            query=query,
            knowledge_base_id=knowledge_base_id,
            top_k=candidate_k
        )

        # Step 3: Perform BM25 search
        bm25_results = BM25Retriever.search(
            db=db,
            query=query,
            knowledge_base_id=knowledge_base_id,
            top_k=candidate_k
        )

        # Step 4: Combine ranked results
        ranked_lists = {
            "semantic": semantic_results,
            "bm25": bm25_results
        }

        # Step 5: Apply Reciprocal Rank Fusion
        fused_results = ReciprocalRankFusion.fuse(
            ranked_lists=ranked_lists,
            top_k=top_k,
            k=rrf_k
        )

        return fused_results