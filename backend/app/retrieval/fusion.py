from dataclasses import replace
from uuid import UUID

from app.retrieval.semantic import RetrievalResult


class ReciprocalRankFusion:

    @staticmethod
    def fuse(
        ranked_lists: dict[str, list[RetrievalResult]],
        top_k: int = 10,
        k: int = 60
    ) -> list[RetrievalResult]:

        # Step 1: Validate parameters
        if k <= 0:
            raise ValueError("RRF constant must be positive")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        # Step 2: Initialize lookup dictionaries
        fused_scores: dict[UUID, float] = {}

        chunk_lookup: dict[UUID, RetrievalResult] = {}

        rank_details: dict[UUID, dict] = {}

        # Step 3: Iterate over retrieval strategies
        for strategy, results in ranked_lists.items():

            seen_ids = set()

            for rank, result in enumerate(
                results,
                start=1
            ):

                chunk_id = result.chunk_id

                # Prevent duplicate contributions
                # from the same retriever
                if chunk_id in seen_ids:
                    continue

                seen_ids.add(chunk_id)

                # Step 4: Calculate RRF contribution
                contribution = 1.0 / (k + rank)

                fused_scores[chunk_id] = (
                    fused_scores.get(chunk_id, 0.0)
                    + contribution
                )

                # Step 5: Preserve original chunk
                chunk_lookup.setdefault(
                    chunk_id,
                    result
                )

                # Step 6: Store retrieval details
                rank_details.setdefault(
                    chunk_id,
                    {}
                )

                rank_details[chunk_id][strategy] = {
                    "rank": rank,
                    "original_score": result.score,
                    "rrf_contribution": contribution
                }

        # Step 7: Sort by fused score
        ranked_ids = sorted(
            fused_scores,
            key=lambda chunk_id: (
                -fused_scores[chunk_id],
                str(chunk_id)
            )
        )

        # Step 8: Construct final retrieval results
        fused_results = []

        for chunk_id in ranked_ids[:top_k]:

            original_result = chunk_lookup[chunk_id]

            metadata = {
                **original_result.metadata,

                "fusion_method": "rrf",

                "rrf_constant": k,

                "retrieval_details": rank_details[
                    chunk_id
                ]
            }

            fused_result = replace(
                original_result,
                score=fused_scores[chunk_id],
                metadata=metadata
            )

            fused_results.append(fused_result)

        return fused_results