import re

from app.schemas.answer_evaluation import (
    AnswerEvaluationRequest,
    JudgeResult,
    AnswerMetricsResponse
)


class AnswerMetricsCalculator:

    @staticmethod
    def safe_ratio(
        numerator: int,
        denominator: int
    ) -> float | None:

        if denominator == 0:

            return None

        return round(
            numerator / denominator,
            6
        )

    @staticmethod
    def calculate(
        data: AnswerEvaluationRequest,
        result: JudgeResult
    ) -> AnswerMetricsResponse:

        claims = result.claims

        total_claims = len(claims)

        # Step 1: Count evidence verdicts
        supported_claims = sum(
            claim.verdict == "supported"

            for claim in claims
        )

        unsupported_claims = sum(
            claim.verdict == "unsupported"

            for claim in claims
        )

        contradicted_claims = sum(
            claim.verdict == "contradicted"

            for claim in claims
        )

        # Step 2: Calculate faithfulness
        faithfulness = (
            AnswerMetricsCalculator.safe_ratio(
                supported_claims,
                total_claims
            )
        )

        unsupported_rate = (
            AnswerMetricsCalculator.safe_ratio(
                unsupported_claims,
                total_claims
            )
        )

        contradiction_rate = (
            AnswerMetricsCalculator.safe_ratio(
                contradicted_claims,
                total_claims
            )
        )

        ungrounded_rate = (
            AnswerMetricsCalculator.safe_ratio(
                unsupported_claims
                + contradicted_claims,

                total_claims
            )
        )

        # Step 3: Identify claims with citations
        cited_claims = [
            claim

            for claim in claims

            if claim.cited_source_ids
        ]

        correctly_cited_claims = sum(
            claim.citation_supported

            for claim in cited_claims
        )

        # Step 4: Calculate citation metrics
        citation_correctness = (
            AnswerMetricsCalculator.safe_ratio(
                correctly_cited_claims,

                len(cited_claims)
            )
        )

        citation_completeness = (
            AnswerMetricsCalculator.safe_ratio(
                len(cited_claims),

                total_claims
            )
        )

        # Step 5: Validate all answer citation IDs
        actual_citation_ids = set(
            re.findall(
                r"\[(S\d+)\]",
                data.answer
            )
        )

        available_source_ids = {
            source.source_id

            for source in data.sources
        }

        invalid_citation_ids = sorted(
            actual_citation_ids
            - available_source_ids
        )

        # Step 6: Normalize judge grades
        answer_relevance = (
            result.relevance_grade / 4
        )

        answer_completeness = (
            result.completeness_grade / 4
        )

        answer_correctness = (
            result.correctness_grade / 4

            if result.correctness_grade is not None

            else None
        )

        # Step 7: Evaluate abstention behavior
        abstention_correctness = None

        if data.expected_answerable is not None:

            expected_abstention = (
                not data.expected_answerable
            )

            abstention_correctness = float(
                result.abstained
                == expected_abstention
            )

        return AnswerMetricsResponse(
            total_claims=total_claims,

            supported_claims=supported_claims,

            unsupported_claims=unsupported_claims,

            contradicted_claims=contradicted_claims,

            faithfulness=faithfulness,

            unsupported_claim_rate=unsupported_rate,

            contradiction_rate=contradiction_rate,

            ungrounded_claim_rate=ungrounded_rate,

            answer_relevance=answer_relevance,

            answer_completeness=answer_completeness,

            answer_correctness=answer_correctness,

            citation_correctness=citation_correctness,

            citation_completeness=citation_completeness,

            invalid_citation_ids=invalid_citation_ids,

            abstention_correctness=abstention_correctness
        )