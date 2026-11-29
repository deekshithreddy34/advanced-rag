from uuid import UUID

from dataclasses import dataclass, replace

from sqlalchemy.orm import Session

from app.retrieval.semantic import RetrievalResult

from app.retrieval.hybrid import HybridRetriever

from app.retrieval.fusion import (
    ReciprocalRankFusion
)

from app.retrieval.query_transformer import (
    QueryTransformer,
    QueryMode
)


@dataclass
class MultiQueryResult:

    generated_queries: list[str]

    results: list[RetrievalResult]


class MultiQueryRetriever:

    @staticmethod
    def search(
        db: Session,
        query: str,
        knowledge_base_id: UUID,
        mode: QueryMode = "decompose",
        max_queries: int = 3,
        top_k: int = 20,
        per_query_k: int = 10,
        rrf_k: int = 60
    ) -> MultiQueryResult:

        if not query.strip():

            raise ValueError(
                "Query cannot be empty"
            )

        if top_k <= 0 or per_query_k <= 0:

            raise ValueError(
                "Retrieval limits must be positive"
            )

        if rrf_k <= 0:

            raise ValueError(
                "RRF constant must be positive"
            )

        # Step 1: Generate alternative queries
        generated_queries = QueryTransformer.transform(
            query=query,

            mode=mode,

            max_queries=max_queries
        )

        if not generated_queries:

            return MultiQueryResult(
                generated_queries=[],

                results=[]
            )

        ranked_lists = {}

        query_matches = {}

        # Step 2: Search each generated query
        for index, generated_query in enumerate(
            generated_queries,
            start=1
        ):

            query_id = f"query_{index}"

            results = HybridRetriever.search(
                db=db,

                query=generated_query,

                knowledge_base_id=knowledge_base_id,

                top_k=per_query_k,

                rrf_k=rrf_k
            )

            ranked_lists[query_id] = results

            # Track which queries found each chunk
            for rank, result in enumerate(
                results,
                start=1
            ):

                query_matches.setdefault(
                    result.chunk_id,
                    []
                )

                query_matches[result.chunk_id].append({
                    "query_id": query_id,

                    "query": generated_query,

                    "rank": rank,

                    "score": result.score,

                    "retrieval_details": (
                        result.metadata.get(
                            "retrieval_details",
                            {}
                        )
                    )
                })

        # Step 3: Fuse all generated-query rankings
        fused_results = ReciprocalRankFusion.fuse(
            ranked_lists=ranked_lists,

            top_k=top_k,

            k=rrf_k
        )

        # Step 4: Preserve debugging metadata
        final_results = []

        for result in fused_results:

            matches = query_matches.get(
                result.chunk_id,
                []
            )

            metadata = {
                **result.metadata,

                "multi_query": {
                    "mode": mode,

                    "generated_queries": (
                        generated_queries
                    ),

                    "matched_queries": matches,

                    "matched_query_count": len(
                        matches
                    )
                }
            }

            final_results.append(
                replace(
                    result,

                    metadata=metadata
                )
            )

        return MultiQueryResult(
            generated_queries=generated_queries,

            results=final_results
        )