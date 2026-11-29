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

from app.evaluation.runner import (
    EvaluationRunner
)

from app.schemas.evaluation import (
    EvaluationRequest,
    EvaluationResponse
)


router = APIRouter(
    prefix=(
        "/knowledge-bases/"
        "{knowledge_base_id}/evaluation"
    ),

    tags=["Evaluation"]
)


@router.post(
    "/retrieval",
    response_model=EvaluationResponse
)
def evaluate_retrieval(
    knowledge_base_id: UUID,

    data: EvaluationRequest,

    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    # Restrict synchronous evaluation workloads.
    total_operations = (
        len(data.dataset.questions)
        * len(data.strategies)
    )

    if total_operations > 100:

        raise HTTPException(
            status_code=400,

            detail=(
                "Synchronous evaluation supports at most "
                "100 question-strategy combinations"
            )
        )

    try:

        return EvaluationRunner.run(
            db=db,

            knowledge_base_id=knowledge_base_id,

            data=data
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,

            detail=str(exc)
        ) from exc