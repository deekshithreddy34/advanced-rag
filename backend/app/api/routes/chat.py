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

from app.generation.pipeline import RAGPipeline

from app.llm.client import LLMError

from app.schemas.chat import (
    ChatRequest,
    ChatResponse
)


router = APIRouter(
    prefix="/knowledge-bases/{knowledge_base_id}/chat",
    tags=["Chat"]
)


@router.post(
    "",
    response_model=ChatResponse
)
def ask_question(
    knowledge_base_id: UUID,

    data: ChatRequest,

    db: Session = Depends(get_db)
):

    # Verify knowledge base ownership
    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    try:

        return RAGPipeline.answer(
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