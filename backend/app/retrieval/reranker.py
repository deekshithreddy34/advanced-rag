from __future__ import annotations

from functools import lru_cache
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from app.core.config import settings

from app.retrieval.semantic import RetrievalResult

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

@lru_cache(maxsize=1)
def get_reranker_model() -> CrossEncoder:
    import torch
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        settings.RERANK_MODEL,
        activation_fn=torch.nn.Identity()
    )


class CrossEncoderReranker:

    @staticmethod
    def rerank(
        query: str,
        candidates: list[RetrievalResult],
        top_k: int | None = None
    ) -> list[RetrievalResult]:

        # Step 1: Validate input
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k is None:
            top_k = settings.RERANK_TOP_K

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not candidates:
            return []

        # Step 2: Load the reranking model
        model = get_reranker_model()

        # Step 3: Construct query-document pairs
        pairs = [
            (query, candidate.content)
            for candidate in candidates
        ]

        # Step 4: Generate relevance scores
        scores = model.predict(
            pairs,
            batch_size=settings.RERANK_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True
        )

        scores = np.asarray(scores).reshape(-1)

        if len(scores) != len(candidates):

            raise RuntimeError(
                "Reranking score count does not "
                "match candidate count"
            )

        if not np.isfinite(scores).all():

            raise RuntimeError(
                "Reranker returned invalid scores"
            )

        # Step 5: Sort by relevance
        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )

        # Step 6: Construct reranked results
        results = []

        for rerank_position, index in enumerate(
            ranked_indices[:top_k],
            start=1
        ):

            candidate = candidates[index]

            metadata = {
                **candidate.metadata,

                "reranking": {
                    "model": settings.RERANK_MODEL,

                    "original_rank": int(index) + 1,

                    "original_score": candidate.score,

                    "reranked_position": rerank_position,

                    "rerank_score": float(scores[index])
                }
            }

            result = replace(
                candidate,

                score=float(scores[index]),

                metadata=metadata
            )

            results.append(result)

        return results
