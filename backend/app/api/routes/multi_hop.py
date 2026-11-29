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

from app.generation.multi_hop import (
    MultiHopPipeline
)

from app.schemas.multi_hop import (
    MultiHopRequest,
    MultiHopSearchResponse,
    MultiHopChatResponse
)


router = APIRouter(
    prefix=(
        "/knowledge-bases/"
        "{knowledge_base_id}/multi-hop"
    ),

    tags=["Multi-Hop RAG"]
)


@router.post(
    "/search",
    response_model=MultiHopSearchResponse
)
def multi_hop_search(
    knowledge_base_id: UUID,

    data: MultiHopRequest,

    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    try:

        return MultiHopPipeline.search(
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

            detail=str(exc)
        ) from exc


@router.post(
    "/chat",
    response_model=MultiHopChatResponse
)
def multi_hop_chat(
    knowledge_base_id: UUID,

    data: MultiHopRequest,

    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    try:

        return MultiHopPipeline.answer(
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

            detail=str(exc)
        ) from exc