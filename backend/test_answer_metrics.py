import math

from app.schemas.answer_evaluation import (
    AnswerEvaluationRequest,
    JudgeResult
)

from app.evaluation.answer_metrics import (
    AnswerMetricsCalculator
)

from app.evaluation.judge import AnswerJudge


request = AnswerEvaluationRequest(
    question=(
        "How long do access and refresh "
        "tokens remain valid?"
    ),

    answer=(
        "Access tokens expire after 15 minutes [S1]. "
        "Refresh tokens expire after 30 days [S1]."
    ),

    sources=[
        {
            "source_id": "S1",

            "content": (
                "Access tokens expire after 15 minutes. "
                "Refresh tokens expire after seven days."
            )
        }
    ],

    expected_answer=(
        "Access tokens expire after 15 minutes "
        "and refresh tokens after seven days."
    ),

    expected_answerable=True
)


judge_result = JudgeResult.model_validate({
    "claims": [
        {
            "claim": (
                "Access tokens expire after 15 minutes."
            ),

            "answer_span": (
                "Access tokens expire after "
                "15 minutes [S1]."
            ),

            "verdict": "supported",

            "cited_source_ids": ["S1"],

            "supporting_source_ids": ["S1"],

            "citation_supported": True,

            "explanation": (
                "The source confirms the expiration time."
            )
        },
        {
            "claim": (
                "Refresh tokens expire after 30 days."
            ),

            "answer_span": (
                "Refresh tokens expire after 30 days [S1]."
            ),

            "verdict": "contradicted",

            "cited_source_ids": ["S1"],

            "supporting_source_ids": [],

            "citation_supported": False,

            "explanation": (
                "The source states seven days, "
                "not 30 days."
            )
        }
    ],

    "relevance_grade": 4,

    "completeness_grade": 4,

    "correctness_grade": 2,

    "abstained": False,

    "explanation": (
        "The answer addresses both questions "
        "but contains one factual error."
    )
})


AnswerJudge.validate_result(
    result=judge_result,

    data=request
)


metrics = AnswerMetricsCalculator.calculate(
    data=request,

    result=judge_result
)


print(
    metrics.model_dump_json(indent=4)
)


assert metrics.total_claims == 2

assert metrics.supported_claims == 1

assert metrics.contradicted_claims == 1

assert math.isclose(
    metrics.faithfulness,
    0.5
)

assert math.isclose(
    metrics.citation_correctness,
    0.5
)

assert metrics.citation_completeness == 1.0

assert metrics.answer_correctness == 0.5

assert metrics.answer_relevance == 1.0

assert metrics.ungrounded_claim_rate == 0.5

assert metrics.abstention_correctness == 1.0

assert metrics.invalid_citation_ids == []


print("\nAll answer metric assertions passed.")