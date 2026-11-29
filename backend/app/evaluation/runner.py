import logging
import math

from dataclasses import asdict

from statistics import mean

from time import perf_counter

from uuid import UUID

from sqlalchemy import select

from sqlalchemy.orm import Session

from app.core.config import settings

from app.models.document import Document

from app.retrieval.semantic import (
    SemanticRetriever,
    RetrievalResult
)

from app.retrieval.bm25 import BM25Retriever

from app.retrieval.hybrid import HybridRetriever

from app.retrieval.pipeline import RetrievalPipeline

from app.retrieval.multi_hop import MultiHopRetriever

from app.evaluation.dataset import build_page_id

from app.evaluation.metrics import MetricsCalculator

from app.schemas.evaluation import (
    EvaluationRequest,
    EvaluationResponse,
    StrategySummary,
    QuestionEvaluationResponse,
    RetrievalMetricResponse,
    EvaluationFailure
)


logger = logging.getLogger(__name__)


class EvaluationRunner:

    @staticmethod
    def validate_dataset(
        db: Session,
        knowledge_base_id: UUID,
        data: EvaluationRequest
    ) -> None:

        # Collect all document IDs in the dataset.
        document_ids = {
            page.document_id

            for question in data.dataset.questions

            for page in question.relevant_pages
        }

        statement = select(
            Document.id
        ).where(
            Document.id.in_(document_ids),

            Document.knowledge_base_id
            == knowledge_base_id
        )

        valid_ids = set(
            db.scalars(statement).all()
        )

        if valid_ids != document_ids:

            raise ValueError(
                "Evaluation dataset references documents "
                "outside the selected knowledge base "
                "or nonexistent documents"
            )

        if (
            "hyde" in data.strategies
            and not settings.HYDE_ENABLED
        ):

            raise ValueError(
                "Enable HYDE_ENABLED before evaluating HyDE"
            )

    @staticmethod
    def retrieve(
        db: Session,
        knowledge_base_id: UUID,
        query: str,
        strategy: str,
        limit: int
    ) -> tuple[list[RetrievalResult], str]:

        common_arguments = {
            "db": db,

            "query": query,

            "knowledge_base_id": knowledge_base_id,

            "top_k": limit
        }

        # Strategy 1: Semantic retrieval
        if strategy == "semantic":

            return (
                SemanticRetriever.search(
                    **common_arguments
                ),

                "semantic"
            )

        # Strategy 2: BM25
        if strategy == "bm25":

            return (
                BM25Retriever.search(
                    **common_arguments
                ),

                "bm25"
            )

        # Strategy 3: Hybrid retrieval
        if strategy == "hybrid":

            return (
                HybridRetriever.search(
                    **common_arguments
                ),

                "hybrid"
            )

        # Strategy 4: Iterative multi-hop retrieval
        if strategy == "multi_hop":

            result = MultiHopRetriever.search(
                **common_arguments,

                max_hops=3,

                per_hop_k=10,

                final_reranking=False
            )

            if result.stop_reason == "planner_error":

                raise RuntimeError(
                    "Multi-hop planner failed"
                )

            return result.results, "multi_hop"

        if strategy not in {
            "cross_encoder",
            "hyde",
            "llm_reranked",
            "multi_query"
        }:

            raise ValueError(
                "Unsupported evaluation strategy"
            )

        # Strategies 5–8: Advanced retrieval
        results = RetrievalPipeline.search(
            **common_arguments,

            retrieval_k=max(limit, 20),

            candidate_k=max(limit * 2, 40),

            use_hyde=(strategy == "hyde"),

            use_reranking=True,

            reranker_type=(
                "llm"
                if strategy == "llm_reranked"
                else "cross_encoder"
            ),

            query_mode=(
                "decompose"
                if strategy == "multi_query"
                else "none"
            ),

            max_queries=3,

            per_query_k=10
        )

        actual_strategy = (
            RetrievalPipeline.get_strategy(results)
        )

        return results, actual_strategy

    @staticmethod
    def extract_page_ids(
        results: list[RetrievalResult]
    ) -> list[str]:

        page_ids = []

        seen = set()

        for result in results:

            if result.page_number is None:

                continue

            page_id = build_page_id(
                result.document_id,

                result.page_number
            )

            if page_id in seen:

                continue

            seen.add(page_id)

            page_ids.append(page_id)

        return page_ids

    @staticmethod
    def percentile_95(
        values: list[float]
    ) -> float | None:

        if not values:

            return None

        ordered = sorted(values)

        index = math.ceil(
            0.95 * len(ordered)
        ) - 1

        return ordered[index]

    @staticmethod
    def summarize(
        strategy: str,
        question_results: list[
            QuestionEvaluationResponse
        ],
        failures: list[EvaluationFailure],
        total_questions: int
    ) -> StrategySummary:

        metrics = [
            result.metrics

            for result in question_results
        ]

        latencies = [
            result.latency_ms

            for result in question_results
        ]

        def average_metric(
            field: str
        ) -> float | None:

            if not metrics:

                return None

            return round(
                mean(
                    getattr(metric, field)

                    for metric in metrics
                ),

                6
            )

        p95 = EvaluationRunner.percentile_95(
            latencies
        )

        return StrategySummary(
            strategy=strategy,

            total_questions=total_questions,

            successful_questions=len(
                question_results
            ),

            failed_questions=len(failures),

            precision_at_k=average_metric(
                "precision"
            ),

            recall_at_k=average_metric(
                "recall"
            ),

            mrr_at_k=average_metric(
                "reciprocal_rank"
            ),

            hit_rate_at_k=average_metric(
                "hit_rate"
            ),

            ndcg_at_k=average_metric(
                "ndcg"
            ),

            mean_f1_at_k=average_metric(
                "f1"
            ),

            average_latency_ms=(
                round(mean(latencies), 2)
                if latencies
                else None
            ),

            p95_latency_ms=(
                round(p95, 2)
                if p95 is not None
                else None
            ),

            failures=failures,

            question_results=question_results
        )

    @staticmethod
    def run(
        db: Session,
        knowledge_base_id: UUID,
        data: EvaluationRequest
    ) -> EvaluationResponse:

        total_start = perf_counter()

        EvaluationRunner.validate_dataset(
            db=db,

            knowledge_base_id=knowledge_base_id,

            data=data
        )

        summaries = []

        # Evaluate every selected strategy.
        for strategy in data.strategies:

            question_results = []

            failures = []

            # Execute every evaluation question.
            for question in data.dataset.questions:

                start_time = perf_counter()

                try:

                    results, actual_strategy = (
                        EvaluationRunner.retrieve(
                            db=db,

                            knowledge_base_id=(
                                knowledge_base_id
                            ),

                            query=question.question,

                            strategy=strategy,

                            limit=data.retrieval_limit
                        )
                    )

                    latency_ms = (
                        perf_counter() - start_time
                    ) * 1000

                    # Prevent fallback results from
                    # being credited to another strategy.
                    expected_strategies = {
                        "cross_encoder":
                            "hybrid_reranked",

                        "hyde":
                            "hybrid_hyde_reranked",

                        "llm_reranked":
                            "hybrid_llm_reranked",

                        "multi_query":
                            "hybrid_multi_query_reranked"
                    }

                    expected = expected_strategies.get(
                        strategy
                    )

                    if (
                        expected is not None

                        and actual_strategy != expected
                    ):

                        raise RuntimeError(
                            "Requested advanced strategy "
                            "could not be confirmed"
                        )

                    # Convert chunk rankings into
                    # unique page rankings.
                    retrieved_pages = (
                        EvaluationRunner.extract_page_ids(
                            results
                        )
                    )[:data.k]

                    labels = (
                        question.get_relevance_labels()
                    )

                    metrics = (
                        MetricsCalculator.evaluate(
                            retrieved_ids=retrieved_pages,

                            relevance_labels=labels,

                            k=data.k
                        )
                    )

                    matched_pages = [
                        page_id

                        for page_id in retrieved_pages

                        if labels.get(page_id, 0) > 0
                    ]

                    question_results.append(
                        QuestionEvaluationResponse(
                            question_id=question.id,

                            question=question.question,

                            category=question.category,

                            strategy=strategy,

                            actual_strategy=actual_strategy,

                            retrieved_pages=retrieved_pages,

                            relevant_pages=list(labels),

                            matched_pages=matched_pages,

                            metrics=RetrievalMetricResponse(
                                **asdict(metrics)
                            ),

                            latency_ms=round(
                                latency_ms,
                                2
                            )
                        )
                    )

                except Exception as exc:

                    db.rollback()

                    logger.exception(
                        "Evaluation failed for "
                        "strategy=%s question=%s",

                        strategy,

                        question.id
                    )

                    failures.append(
                        EvaluationFailure(
                            question_id=question.id,

                            error=type(exc).__name__
                        )
                    )

            summaries.append(
                EvaluationRunner.summarize(
                    strategy=strategy,

                    question_results=question_results,

                    failures=failures,

                    total_questions=len(
                        data.dataset.questions
                    )
                )
            )

        total_latency = (
            perf_counter() - total_start
        ) * 1000

        return EvaluationResponse(
            dataset_name=data.dataset.name,

            total_questions=len(
                data.dataset.questions
            ),

            k=data.k,

            retrieval_limit=data.retrieval_limit,

            total_latency_ms=round(
                total_latency,
                2
            ),

            summaries=summaries
        )