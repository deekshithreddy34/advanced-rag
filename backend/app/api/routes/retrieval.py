from time import perf_counter
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db

from app.api.routes.document import (
    verify_knowledge_base
)

from app.retrieval.semantic import (
    SemanticRetriever,
    RetrievalResult
)

from app.retrieval.bm25 import BM25Retriever

from app.retrieval.hybrid import HybridRetriever

from app.retrieval.hyde import HyDERetriever

from app.retrieval.pipeline import RetrievalPipeline

from app.schemas.retrieval import (
    RetrievalRequest,
    HybridRetrievalRequest,
    RerankRetrievalRequest,
    AdvancedRetrievalRequest,
    RetrievalResponse,
    RetrievalResultResponse
)


router = APIRouter(
    prefix="/knowledge-bases/{knowledge_base_id}/retrieve",
    tags=["Retrieval"]
)


def build_retrieval_response(
    query: str,
    strategy: str,
    results: list[RetrievalResult],
    start_time: float
) -> RetrievalResponse:

    latency_ms = (
        perf_counter() - start_time
    ) * 1000

    return RetrievalResponse(
        query=query,

        strategy=strategy,

        total_results=len(results),

        latency_ms=round(latency_ms, 2),

        results=[
            RetrievalResultResponse.model_validate(
                result
            )
            for result in results
        ]
    )


@router.post(
    "/semantic",
    response_model=RetrievalResponse
)
def semantic_search(
    knowledge_base_id: UUID,
    data: RetrievalRequest,
    db: Session = Depends(get_db)
):

    verify_knowledge_base(db, knowledge_base_id)

    start_time = perf_counter()

    try:

        results = SemanticRetriever.search(
            db=db,
            query=data.query,
            knowledge_base_id=knowledge_base_id,
            top_k=data.top_k
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    return build_retrieval_response(
        data.query,
        "semantic",
        results,
        start_time
    )


@router.post(
    "/bm25",
    response_model=RetrievalResponse
)
def bm25_search(
    knowledge_base_id: UUID,
    data: RetrievalRequest,
    db: Session = Depends(get_db)
):

    verify_knowledge_base(db, knowledge_base_id)

    start_time = perf_counter()

    try:

        results = BM25Retriever.search(
            db=db,
            query=data.query,
            knowledge_base_id=knowledge_base_id,
            top_k=data.top_k
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    return build_retrieval_response(
        data.query,
        "bm25",
        results,
        start_time
    )


@router.post(
    "/hybrid",
    response_model=RetrievalResponse
)
def hybrid_search(
    knowledge_base_id: UUID,
    data: HybridRetrievalRequest,
    db: Session = Depends(get_db)
):

    verify_knowledge_base(db, knowledge_base_id)

    start_time = perf_counter()

    try:

        results = HybridRetriever.search(
            db=db,
            query=data.query,
            knowledge_base_id=knowledge_base_id,
            top_k=data.top_k,
            candidate_k=data.candidate_k,
            rrf_k=data.rrf_k
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    return build_retrieval_response(
        data.query,
        "hybrid",
        results,
        start_time
    )


@router.post(
    "/rerank",
    response_model=RetrievalResponse
)
def reranked_search(
    knowledge_base_id: UUID,
    data: RerankRetrievalRequest,
    db: Session = Depends(get_db)
):

    verify_knowledge_base(db, knowledge_base_id)

    start_time = perf_counter()

    try:

        results = RetrievalPipeline.search(
            db=db,
            query=data.query,
            knowledge_base_id=knowledge_base_id,
            top_k=data.top_k,
            retrieval_k=data.retrieval_k,
            candidate_k=data.candidate_k,
            rrf_k=data.rrf_k,
            use_reranking=True,
            use_hyde=False,
            reranker_type="cross_encoder"
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    return build_retrieval_response(
        data.query,
        RetrievalPipeline.get_strategy(results),
        results,
        start_time
    )


@router.post(
    "/hyde",
    response_model=RetrievalResponse
)
def hyde_search(
    knowledge_base_id: UUID,
    data: RetrievalRequest,
    db: Session = Depends(get_db)
):

    verify_knowledge_base(db, knowledge_base_id)

    if not settings.HYDE_ENABLED:

        raise HTTPException(
            status_code=400,
            detail="HyDE is disabled"
        )

    start_time = perf_counter()

    try:

        results = HyDERetriever.search(
            db=db,
            query=data.query,
            knowledge_base_id=knowledge_base_id,
            top_k=data.top_k
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    return build_retrieval_response(
        data.query,
        "hyde",
        results,
        start_time
    )


@router.post(
    "/advanced",
    response_model=RetrievalResponse
)
def advanced_search(
    knowledge_base_id: UUID,
    data: AdvancedRetrievalRequest,
    db: Session = Depends(get_db)
):

    verify_knowledge_base(db, knowledge_base_id)

    start_time = perf_counter()

    try:

        results = RetrievalPipeline.search(
            db=db,

            query=data.query,

            knowledge_base_id=knowledge_base_id,

            top_k=data.top_k,

            retrieval_k=data.retrieval_k,

            candidate_k=data.candidate_k,

            rrf_k=data.rrf_k,

            use_reranking=data.use_reranking,

            use_hyde=data.use_hyde,

            reranker_type=data.reranker_type,

            query_mode=data.query_mode,

            max_queries=data.max_queries,

            per_query_k=data.per_query_k
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    return build_retrieval_response(
        data.query,
        RetrievalPipeline.get_strategy(results),
        results,
        start_time
    )