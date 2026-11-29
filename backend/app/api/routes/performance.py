from fastapi import APIRouter

from app.core.config import settings

from app.retrieval.bm25_cache import bm25_cache

from app.ingestion.embeddings import EmbeddingEngine

from app.db.session import engine


router = APIRouter(
    prefix="/performance",

    tags=["Performance"]
)


@router.get("/stats")
def get_performance_stats():

    return {
        "bm25_cache": {
            "enabled": settings.BM25_CACHE_ENABLED,

            **bm25_cache.stats()
        },

        "embedding_cache": (
            EmbeddingEngine.cache_stats()
        ),

        "database_pool": {
            "size": engine.pool.size(),

            "checked_in": engine.pool.checkedin(),

            "checked_out": engine.pool.checkedout(),

            "overflow": engine.pool.overflow(),

            "status": engine.pool.status()
        },

        "llm_http_pool": {
            "max_connections": (
                settings.LLM_MAX_CONNECTIONS
            ),

            "max_keepalive_connections": (
                settings
                .LLM_MAX_KEEPALIVE_CONNECTIONS
            ),

            "keepalive_expiry": (
                settings.LLM_KEEPALIVE_EXPIRY
            )
        }
    }