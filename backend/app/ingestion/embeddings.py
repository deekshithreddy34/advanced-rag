from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from app.core.config import settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        settings.EMBEDDING_MODEL
    )


@lru_cache(
    maxsize=settings.EMBEDDING_CACHE_MAX_ENTRIES
)
def get_cached_query_embedding(
    query: str
) -> tuple[float, ...]:

    embedding = EmbeddingEngine.embed_documents(
        [query]
    )[0]

    # Store an immutable representation
    return tuple(embedding)


class EmbeddingEngine:

    @staticmethod
    def embed_documents(
        texts: list[str]
    ) -> list[list[float]]:

        if not texts:

            return []

        model = get_embedding_model()

        # Validate model input token limits
        for index, text in enumerate(texts):

            token_ids = model.tokenizer.encode(
                text,

                add_special_tokens=True,

                truncation=False
            )

            if len(token_ids) > model.max_seq_length:

                raise ValueError(
                    f"Text {index} exceeds embedding "
                    "model token limit."
                )

        embeddings = model.encode(
            texts,

            batch_size=settings.EMBEDDING_BATCH_SIZE,

            normalize_embeddings=True,

            convert_to_numpy=True,

            show_progress_bar=False
        )

        return embeddings.tolist()

    @staticmethod
    def embed_query(
        query: str
    ) -> list[float]:

        query = query.strip()

        if not query:

            raise ValueError(
                "Query cannot be empty"
            )

        if not settings.EMBEDDING_CACHE_ENABLED:

            return EmbeddingEngine.embed_documents(
                [query]
            )[0]

        cached_embedding = (
            get_cached_query_embedding(query)
        )

        # Return a copy rather than exposing cached data
        return list(cached_embedding)

    @staticmethod
    def get_dimension() -> int:

        model = get_embedding_model()

        return model.get_sentence_embedding_dimension()

    @staticmethod
    def cache_stats() -> dict:

        info = (
            get_cached_query_embedding.cache_info()
        )

        total = info.hits + info.misses

        return {
            "enabled": settings.EMBEDDING_CACHE_ENABLED,

            "hits": info.hits,

            "misses": info.misses,

            "max_entries": info.maxsize,

            "size": info.currsize,

            "hit_rate": (
                round(info.hits / total, 4)
                if total
                else 0.0
            )
        }

    @staticmethod
    def clear_cache() -> None:

        get_cached_query_embedding.cache_clear()
