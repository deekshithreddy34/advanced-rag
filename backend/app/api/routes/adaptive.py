from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from sqlalchemy.orm import Session

from app.db.session import get_db

from app.api.routes.document import (
    verify_knowledge_base
)

from app.llm.client import LLMError

from app.generation.adaptive import (
    AdaptiveRAGPipeline
)

from app.schemas.adaptive import (
    AdaptiveChatRequest,
    AdaptiveChatResponse,
    AdaptiveRouteResponse
)


router = APIRouter(
    prefix=(
        "/knowledge-bases/"
        "{knowledge_base_id}/adaptive"
    ),

    tags=["Adaptive RAG"]
)


@router.post(
    "/route",
    response_model=AdaptiveRouteResponse
)
def inspect_routing(
    knowledge_base_id: UUID,

    data: AdaptiveChatRequest,

    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    try:

        return AdaptiveRAGPipeline.preview_route(
            db=db,

            knowledge_base_id=knowledge_base_id,

            data=data
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,

            detail=str(exc)
        ) from exc


@router.post(
    "/chat",
    response_model=AdaptiveChatResponse
)
def adaptive_chat(
    knowledge_base_id: UUID,

    data: AdaptiveChatRequest,

    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    try:

        return AdaptiveRAGPipeline.answer(
            db=db,

            knowledge_base_id=knowledge_base_id,

            data=data
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,

            detail=str(exc)
        ) from exc

    except LLMError as exc:

        raise HTTPException(
            status_code=502,

            detail="Adaptive answer generation failed"
        ) from exc