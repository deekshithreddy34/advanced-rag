from time import perf_counter

from app.evaluation.judge import AnswerJudge

from app.evaluation.answer_metrics import (
    AnswerMetricsCalculator
)

from app.schemas.answer_evaluation import (
    AnswerEvaluationRequest,
    AnswerEvaluationResponse
)


class AnswerEvaluator:

    @staticmethod
    def evaluate(
        data: AnswerEvaluationRequest
    ) -> AnswerEvaluationResponse:

        start_time = perf_counter()

        # Step 1: Evaluate answer using LLM
        execution = AnswerJudge.evaluate(
            data=data
        )

        # Step 2: Calculate deterministic metrics
        metrics = (
            AnswerMetricsCalculator.calculate(
                data=data,

                result=execution.result
            )
        )

        latency_ms = (
            perf_counter() - start_time
        ) * 1000

        # Step 3: Return complete evaluation
        return AnswerEvaluationResponse(
            question=data.question,

            answer=data.answer,

            expected_answer=data.expected_answer,

            judge_model=execution.model,

            metrics=metrics,

            claims=execution.result.claims,

            abstained=execution.result.abstained,

            explanation=(
                execution.result.explanation
            ),

            usage=execution.usage,

            latency_ms=round(
                latency_ms,
                2
            )
        )