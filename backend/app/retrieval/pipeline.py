import logging

from uuid import UUID
from dataclasses import replace
from typing import Literal

from sqlalchemy.orm import Session

from app.core.config import settings

from app.llm.client import LLMError

from app.retrieval.semantic import (
    SemanticRetriever,
    RetrievalResult
)

from app.retrieval.bm25 import BM25Retriever

from app.retrieval.hyde import HyDERetriever

from app.retrieval.fusion import ReciprocalRankFusion

from app.retrieval.reranker import CrossEncoderReranker

from app.retrieval.llm_reranker import LLMReranker

from app.retrieval.multi_query import MultiQueryRetriever

from app.retrieval.query_transformer import QueryMode


logger = logging.getLogger(__name__)


RerankerType = Literal[
    "none",
    "cross_encoder",
    "llm"
]


class RetrievalPipeline:

    @staticmethod
    def search(
        db: Session,
        query: str,
        knowledge_base_id: UUID,
        top_k: int | None = None,
        retrieval_k: int = 20,
        candidate_k: int | None = None,
        rrf_k: int = 60,
        use_reranking: bool = True,
        use_hyde: bool = False,
        reranker_type: RerankerType = "cross_encoder",
        query_mode: QueryMode = "none",
        max_queries: int = 3,
        per_query_k: int = 10
    ) -> list[RetrievalResult]:

        # Step 1: Validate parameters
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k is None:
            top_k = settings.RERANK_TOP_K

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if retrieval_k < top_k:
            raise ValueError(
                "retrieval_k must be at least top_k"
            )

        if candidate_k is None:
            candidate_k = max(retrieval_k * 2, 20)

        if candidate_k < retrieval_k:
            raise ValueError(
                "candidate_k must be at least retrieval_k"
            )

        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")

        if reranker_type not in {
            "none", "cross_encoder", "llm"
        }:
            raise ValueError("Unsupported reranker")

        if query_mode not in {
            "none", "rewrite", "expand", "decompose"
        }:
            raise ValueError("Unsupported query mode")

        if not 1 <= max_queries <= 5:
            raise ValueError(
                "max_queries must be between 1 and 5"
            )

        if not 1 <= per_query_k <= 50:
            raise ValueError(
                "per_query_k must be between 1 and 50"
            )

        requested_reranker = (
            reranker_type
            if use_reranking
            else "none"
        )

        if (
            requested_reranker == "llm"
            and top_k > LLMReranker.MAX_CANDIDATES
        ):
            raise ValueError(
                "top_k exceeds LLM reranking limit"
            )

        actual_reranker = requested_reranker

        fallback_used = False

        hyde_active = False

        multi_query_active = False

        generated_queries = []

        # Step 2: Original semantic retrieval
        semantic_results = SemanticRetriever.search(
            db=db,
            query=query,
            knowledge_base_id=knowledge_base_id,
            top_k=candidate_k
        )

        # Step 3: Original BM25 retrieval
        bm25_results = BM25Retriever.search(
            db=db,
            query=query,
            knowledge_base_id=knowledge_base_id,
            top_k=candidate_k
        )

        ranked_lists = {
            "semantic": semantic_results,
            "bm25": bm25_results
        }

        hyde_lookup = {}

        multi_query_lookup = {}

        # Step 4: Optional HyDE
        if use_hyde and settings.HYDE_ENABLED:

            hyde_results = HyDERetriever.search(
                db=db,
                query=query,
                knowledge_base_id=knowledge_base_id,
                top_k=candidate_k
            )

            if hyde_results:

                ranked_lists["hyde"] = hyde_results

                hyde_active = True

                hyde_lookup = {
                    result.chunk_id:
                    result.metadata["hyde"]

                    for result in hyde_results
                }

        # Step 5: Optional multi-query retrieval
        if query_mode != "none":

            multi_query_result = (
                MultiQueryRetriever.search(
                    db=db,

                    query=query,

                    knowledge_base_id=knowledge_base_id,

                    mode=query_mode,

                    max_queries=max_queries,

                    top_k=candidate_k,

                    per_query_k=per_query_k,

                    rrf_k=rrf_k
                )
            )

            generated_queries = (
                multi_query_result.generated_queries
            )

            if multi_query_result.results:

                ranked_lists["multi_query"] = (
                    multi_query_result.results
                )

                multi_query_active = True

                multi_query_lookup = {
                    result.chunk_id:
                    result.metadata["multi_query"]

                    for result in (
                        multi_query_result.results
                    )
                }

        # Step 6: Final rank fusion
        candidates = ReciprocalRankFusion.fuse(
            ranked_lists=ranked_lists,

            top_k=retrieval_k,

            k=rrf_k
        )

        if not candidates:
            return []

        # Step 7: Preserve retrieval diagnostics
        enriched_candidates = []

        for candidate in candidates:

            metadata = {
                **candidate.metadata
            }

            if candidate.chunk_id in hyde_lookup:

                metadata["hyde"] = hyde_lookup[
                    candidate.chunk_id
                ]

            if candidate.chunk_id in multi_query_lookup:

                metadata["multi_query"] = (
                    multi_query_lookup[
                        candidate.chunk_id
                    ]
                )

            enriched_candidates.append(
                replace(
                    candidate,
                    metadata=metadata
                )
            )

        candidates = enriched_candidates

        # Step 8: Optional reranking
        if requested_reranker == "llm":

            try:

                results = LLMReranker.rerank(
                    query=query,

                    candidates=candidates,

                    top_k=top_k
                )

            except LLMError:

                logger.warning(
                    "LLM reranker failed. "
                    "Using cross-encoder fallback."
                )

                fallback_used = True

                actual_reranker = "cross_encoder"

                results = CrossEncoderReranker.rerank(
                    query=query,

                    candidates=candidates,

                    top_k=top_k
                )

        elif requested_reranker == "cross_encoder":

            results = CrossEncoderReranker.rerank(
                query=query,

                candidates=candidates,

                top_k=top_k
            )

        else:

            results = candidates[:top_k]

        # Step 9: Attach pipeline metadata
        return [
            replace(
                result,

                metadata={
                    **result.metadata,

                    "pipeline": {
                        "hyde_requested": use_hyde,

                        "hyde_active": hyde_active,

                        "query_mode": query_mode,

                        "multi_query_active": (
                            multi_query_active
                        ),

                        "generated_queries": (
                            generated_queries
                        ),

                        "generated_query_count": len(
                            generated_queries
                        ),

                        "reranking_enabled": (
                            actual_reranker != "none"
                        ),

                        "reranker_requested": (
                            requested_reranker
                        ),

                        "reranker_used": (
                            actual_reranker
                        ),

                        "reranker_fallback": (
                            fallback_used
                        ),

                        "candidate_k": candidate_k,

                        "retrieval_k": retrieval_k,

                        "top_k": top_k,

                        "per_query_k": per_query_k
                    }
                }
            )

            for result in results
        ]

    @staticmethod
    def get_strategy(
        results: list[RetrievalResult]
    ) -> str:

        if not results:
            return "no_results"

        metadata = results[0].metadata.get(
            "pipeline",
            {}
        )

        strategy = "hybrid"

        if metadata.get("hyde_active"):
            strategy += "_hyde"

        if metadata.get("multi_query_active"):
            strategy += "_multi_query"

        reranker = metadata.get(
            "reranker_used",
            "none"
        )

        if reranker == "cross_encoder":

            strategy += "_reranked"

        elif reranker == "llm":

            strategy += "_llm_reranked"

        return strategy