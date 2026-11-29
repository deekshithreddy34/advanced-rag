from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    Depends,
    HTTPException
)

from fastapi.middleware.cors import CORSMiddleware

from sqlalchemy import text

from sqlalchemy.orm import Session

from sqlalchemy.exc import SQLAlchemyError

from app.core.config import settings

from app.db.session import get_db, engine

from app.llm.client import LLMClient

from app.retrieval.bm25_cache import bm25_cache

from app.ingestion.embeddings import EmbeddingEngine

from app.api.routes.knowledge_base import (
    router as knowledge_base_router
)

from app.api.routes.document import (
    router as document_router
)

from app.api.routes.retrieval import (
    router as retrieval_router
)

from app.api.routes.chat import (
    router as chat_router
)

from app.api.routes.conversation import (
    router as conversation_router
)

from app.api.routes.document_index import (
    router as document_index_router
)

from app.api.routes.pageindex import (
    router as pageindex_router
)

from app.api.routes.multi_hop import (
    router as multi_hop_router
)

from app.api.routes.evaluation import (
    router as evaluation_router
)

from app.api.routes.answer_evaluation import (
    router as answer_evaluation_router
)

from app.api.routes.benchmark import (
    router as benchmark_router
)

from app.api.routes.performance import (
    router as performance_router
)

from app.api.routes.adaptive import (
    router as adaptive_router
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Advanced RAG platform starting...")

    try:

        yield

    finally:

        LLMClient.close()

        bm25_cache.clear()

        EmbeddingEngine.clear_cache()

        engine.dispose()

        print("Application resources released.")


app = FastAPI(
    title=settings.APP_NAME,

    version=settings.APP_VERSION,

    debug=settings.DEBUG,

    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,

    allow_origins=settings.CORS_ORIGINS,

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"]
)


routers = [
    knowledge_base_router,
    document_router,
    retrieval_router,
    chat_router,
    conversation_router,
    document_index_router,
    pageindex_router,
    multi_hop_router,
    evaluation_router,
    answer_evaluation_router,
    benchmark_router,
    performance_router,
    adaptive_router
]


for router in routers:

    app.include_router(
        router,

        prefix="/api/v1"
    )


@app.get("/")
def root():

    return {
        "message": f"{settings.APP_NAME} is running",

        "version": settings.APP_VERSION
    }


@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


@app.get("/health/db")
def database_health(
    db: Session = Depends(get_db)
):

    try:

        db.execute(text("SELECT 1"))

        return {
            "status": "healthy",

            "database": "connected"
        }

    except SQLAlchemyError as exc:

        raise HTTPException(
            status_code=503,

            detail="Database connection unavailable"
        ) from exc
