from app.schemas.answer_evaluation import (
    AnswerEvaluationRequest
)

from app.evaluation.answer_evaluator import (
    AnswerEvaluator
)


request = AnswerEvaluationRequest(
    question=(
        "How does JWT authentication work "
        "and how long do access tokens remain valid?"
    ),

    answer=(
        "JWT authentication uses signed tokens [S1]. "
        "Access tokens remain valid for 24 hours [S2]. "
        "All JWT tokens are encrypted using AES-256."
    ),

    sources=[
        {
            "source_id": "S1",

            "content": (
                "The authentication service uses "
                "signed JWT tokens to verify identity."
            )
        },
        {
            "source_id": "S2",

            "content": (
                "Access tokens expire after 15 minutes."
            )
        }
    ],

    expected_answer=(
        "JWT authentication uses signed tokens "
        "to verify identity. Access tokens "
        "expire after 15 minutes."
    ),

    expected_answerable=True
)


evaluation = AnswerEvaluator.evaluate(
    data=request
)


print("\nJudge model:")

print(evaluation.judge_model)


print("\nEvaluation metrics:")

print(
    evaluation.metrics.model_dump_json(
        indent=4
    )
)


print("\nClaim evaluations:")


for index, claim in enumerate(
    evaluation.claims,
    start=1
):

    print("\nClaim:", index)

    print("Statement:", claim.claim)

    print("Verdict:", claim.verdict)

    print("Citations:", claim.cited_source_ids)

    print("Explanation:", claim.explanation)


print("\nEvaluation latency:")

print(evaluation.latency_ms)


print("\nToken usage:")

print(evaluation.usage)