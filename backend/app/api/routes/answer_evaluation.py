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

from app.evaluation.answer_evaluator import (
    AnswerEvaluator
)

from app.schemas.answer_evaluation import (
    AnswerEvaluationRequest,
    AnswerEvaluationResponse
)


router = APIRouter(
    prefix=(
        "/knowledge-bases/"
        "{knowledge_base_id}/evaluation"
    ),

    tags=["Evaluation"]
)


@router.post(
    "/answer",
    response_model=AnswerEvaluationResponse
)
def evaluate_answer(
    knowledge_base_id: UUID,

    data: AnswerEvaluationRequest,

    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    # Release the database read transaction
    # before making the external LLM request.
    db.rollback()

    try:

        return AnswerEvaluator.evaluate(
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

            detail="Answer evaluation failed"
        ) from exc