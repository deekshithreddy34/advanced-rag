import re

from uuid import UUID
from dataclasses import asdict
from statistics import mean
from time import perf_counter

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings

from app.models.document import Document
from app.models.document_index import DocumentIndex

from app.evaluation.runner import EvaluationRunner
from app.evaluation.metrics import MetricsCalculator
from app.evaluation.dataset import build_page_id

from app.evaluation.answer_evaluator import AnswerEvaluator

from app.generation.context import ContextBuilder
from app.generation.prompts import PromptBuilder

from app.pageindex.pipeline import PageIndexPipeline

from app.llm.client import LLMClient

from app.schemas.pageindex import PageIndexSearchRequest

from app.schemas.answer_evaluation import (
    AnswerEvaluationRequest,
    EvaluationSource
)

from app.schemas.benchmark import (
    BenchmarkQuestion,
    BenchmarkRunRequest
)


class BenchmarkEngine:

    EXPECTED_STRATEGIES = {
        "cross_encoder": "hybrid_reranked",
        "hyde": "hybrid_hyde_reranked",
        "llm_reranked": "hybrid_llm_reranked",
        "multi_query": "hybrid_multi_query_reranked"
    }

    @staticmethod
    def get_pageindex_document(
        db: Session,
        knowledge_base_id: UUID
    ):

        documents = list(
            db.scalars(
                select(Document).where(
                    Document.knowledge_base_id
                    == knowledge_base_id
                )
            ).all()
        )

        # PageIndex currently searches one document.
        # Restrict this comparison to a single-document KB.
        if len(documents) != 1:

            raise ValueError(
                "PageIndex benchmarking currently requires "
                "a single-document knowledge base"
            )

        document = documents[0]

        index = db.scalar(
            select(DocumentIndex).where(
                DocumentIndex.document_id == document.id
            )
        )

        if index is None:

            raise ValueError(
                "Build the document PageIndex before benchmarking"
            )

        return document, index

    @staticmethod
    def retrieve(
        db: Session,
        knowledge_base_id: UUID,
        question: BenchmarkQuestion,
        strategy: str,
        config: BenchmarkRunRequest
    ) -> dict:

        # PageIndex retrieval
        if strategy == "pageindex":

            document, index = (
                BenchmarkEngine.get_pageindex_document(
                    db,
                    knowledge_base_id
                )
            )

            document_id = document.id

            db.expunge(document)
            db.expunge(index)
            db.rollback()

            response = PageIndexPipeline.search(
                document=document,
                index=index,
                data=PageIndexSearchRequest(
                    query=question.question,
                    beam_width=3,
                    max_depth=8,
                    max_pages=config.retrieval_limit,
                    max_characters=40000
                )
            )

            sources = [
                source.model_dump(mode="json")
                for source in response.sources
            ]

            retrieved_pages = [
                build_page_id(
                    document_id,
                    source.page_number
                )
                for source in response.sources
            ]

            # Select whole source blocks under a
            # common generation-context budget.
            selected_sources = []
            blocks = []

            for source in sources:

                block = (
                    f"[{source['source_id']}]\n"
                    f"Filename: {source['filename']}\n"
                    f"Page: {source['page_number']}\n"
                    f"Content:\n{source['content']}"
                )

                candidate_context = "\n\n---\n\n".join(
                    blocks + [block]
                )

                if (
                    len(candidate_context)
                    > config.context_max_characters
                ):
                    continue

                blocks.append(block)
                selected_sources.append(source)

            return {
                "actual_strategy": "pageindex",
                "retrieved_pages": retrieved_pages,
                "context": "\n\n---\n\n".join(blocks),
                "sources": selected_sources,
                "retrieval_diagnostics": {
                    "depth_limit_reached": (
                        response.depth_limit_reached
                    ),
                    "evidence_limit_reached": (
                        response.evidence_limit_reached
                    ),
                    "traversal_steps": [
                        step.model_dump(mode="json")
                        for step in response.traversal_steps
                    ]
                }
            }

        # All existing chunk-based retrieval strategies
        results, actual_strategy = (
            EvaluationRunner.retrieve(
                db=db,
                knowledge_base_id=knowledge_base_id,
                query=question.question,
                strategy=strategy,
                limit=config.retrieval_limit
            )
        )

        expected_strategy = (
            BenchmarkEngine.EXPECTED_STRATEGIES.get(
                strategy
            )
        )

        if (
            expected_strategy is not None
            and actual_strategy != expected_strategy
        ):

            raise RuntimeError(
                "Requested advanced strategy could not be confirmed"
            )

        retrieved_pages = (
            EvaluationRunner.extract_page_ids(results)
        )

        bundle = ContextBuilder.build(
            results=results,
            max_characters=config.context_max_characters
        )

        sources = [
            {
                "source_id": source.source_id,
                "document_id": str(
                    source.result.document_id
                ),
                "chunk_id": str(
                    source.result.chunk_id
                ),
                "filename": source.result.filename,
                "page_number": source.result.page_number,
                "content": source.result.content,
                "metadata": source.result.metadata
            }
            for source in bundle.sources
        ]

        return {
            "actual_strategy": actual_strategy,
            "retrieved_pages": retrieved_pages,
            "context": bundle.context,
            "sources": sources,
            "retrieval_diagnostics": {}
        }

    @staticmethod
    def execute(
        db: Session,
        knowledge_base_id: UUID,
        question: BenchmarkQuestion,
        strategy: str,
        config: BenchmarkRunRequest
    ) -> dict:

        total_start = perf_counter()

        retrieval_start = perf_counter()

        # Step 1: Retrieve evidence once
        retrieval = BenchmarkEngine.retrieve(
            db=db,
            knowledge_base_id=knowledge_base_id,
            question=question,
            strategy=strategy,
            config=config
        )

        retrieval_latency = (
            perf_counter() - retrieval_start
        ) * 1000

        # We have copied retrieval data into dictionaries.
        # Release the database transaction.
        db.rollback()

        sources = retrieval["sources"]

        # Step 2: Calculate retrieval metrics
        retrieval_metrics = {}

        if question.expected_answerable:

            metrics = MetricsCalculator.evaluate(
                retrieved_ids=retrieval["retrieved_pages"],
                relevance_labels=(
                    question.get_relevance_labels()
                ),
                k=config.k
            )

            retrieval_metrics = asdict(metrics)

        # Step 3: Generate an answer
        generation_start = perf_counter()

        generation_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0
        }

        generation_model = None
        raw_answer = None
        citation_ids_valid = True

        if not sources:

            answer = (
                "I could not find sufficient information "
                "in the supplied documents."
            )

        else:

            messages = PromptBuilder.build(
                question=question.question,
                context=retrieval["context"]
            )

            response = LLMClient.generate(
                messages=messages
            )

            generation_model = response.model

            generation_usage = {
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": (
                    response.completion_tokens
                ),
                "total_tokens": response.total_tokens
            }

            raw_answer = response.content

            answer = raw_answer

            if answer.strip() == "INSUFFICIENT_EVIDENCE":

                answer = (
                    "I could not find sufficient information "
                    "in the supplied documents."
                )

            else:

                cited_ids = set(
                    re.findall(r"\[(S\d+)\]", answer)
                )

                valid_ids = {
                    source["source_id"]
                    for source in sources
                }

                citation_ids_valid = (
                    bool(cited_ids)
                    and cited_ids.issubset(valid_ids)
                )

                # Match our existing RAG citation policy
                if not citation_ids_valid:

                    answer = (
                        "I could not produce an answer "
                        "with valid document citations."
                    )

        generation_latency = (
            perf_counter() - generation_start
        ) * 1000

        # Step 4: Evaluate the delivered answer
        evaluation_request = AnswerEvaluationRequest(
            question=question.question,
            answer=answer,
            sources=[
                EvaluationSource(
                    source_id=source["source_id"],
                    filename=source["filename"],
                    page_number=source["page_number"],
                    content=source["content"]
                )
                for source in sources
            ],
            expected_answer=question.expected_answer,
            expected_answerable=(
                question.expected_answerable
            )
        )

        evaluation = AnswerEvaluator.evaluate(
            data=evaluation_request
        )

        # Step 5: Preserve exact context and diagnostics
        total_latency = (
            perf_counter() - total_start
        ) * 1000

        return {
            "actual_strategy": retrieval["actual_strategy"],
            "answer": answer,
            "retrieval_metrics": retrieval_metrics,
            "answer_metrics": (
                evaluation.metrics.model_dump(mode="json")
            ),
            "evidence": sources,
            "latency_ms": round(total_latency, 2),
            "diagnostics": {
                "retrieved_pages": (
                    retrieval["retrieved_pages"][:config.k]
                ),
                "relevant_pages": [
                    page.page_id
                    for page in question.relevant_pages
                ],
                "expected_answer": question.expected_answer,
                "expected_answerable": (
                    question.expected_answerable
                ),
                "exact_context": retrieval["context"],
                "raw_generated_answer": raw_answer,
                "citation_ids_valid": citation_ids_valid,
                "generation_model": generation_model,
                "judge_model": evaluation.judge_model,
                "retrieval_latency_ms": round(
                    retrieval_latency, 2
                ),
                "generation_latency_ms": round(
                    generation_latency, 2
                ),
                "judge_latency_ms": evaluation.latency_ms,
                "generation_usage": generation_usage,
                "judge_usage": (
                    evaluation.usage.model_dump(mode="json")
                ),
                "claims": [
                    claim.model_dump(mode="json")
                    for claim in evaluation.claims
                ],
                "abstained": evaluation.abstained,
                "judge_explanation": evaluation.explanation,
                **retrieval["retrieval_diagnostics"]
            }
        }

    @staticmethod
    def summarize(
        records: list,
        strategies: list[str]
    ) -> dict:

        summaries = []

        for strategy in strategies:

            strategy_records = [
                record
                for record in records
                if record.strategy == strategy
            ]

            successful = [
                record
                for record in strategy_records
                if record.status == "completed"
            ]

            def aggregate_metrics(attribute):

                values = {}

                for record in successful:

                    metrics = getattr(record, attribute)

                    for key, value in metrics.items():

                        if (
                            isinstance(value, (int, float))
                            and not isinstance(value, bool)
                        ):

                            values.setdefault(
                                key, []
                            ).append(value)

                return {
                    key: {
                        "mean": round(mean(items), 6),
                        "sample_count": len(items)
                    }
                    for key, items in values.items()
                }

            generation_tokens = sum(
                record.diagnostics.get(
                    "generation_usage", {}
                ).get("total_tokens", 0)
                for record in successful
            )

            judge_tokens = sum(
                record.diagnostics.get(
                    "judge_usage", {}
                ).get("total_tokens", 0)
                for record in successful
            )

            summaries.append({
                "strategy": strategy,

                "total_questions": len(strategy_records),

                "successful_questions": len(successful),

                "failed_questions": (
                    len(strategy_records) - len(successful)
                ),

                "success_rate": (
                    len(successful) / len(strategy_records)
                    if strategy_records
                    else None
                ),

                "retrieval_metrics": aggregate_metrics(
                    "retrieval_metrics"
                ),

                "answer_metrics": aggregate_metrics(
                    "answer_metrics"
                ),

                "average_latency_ms": (
                    round(
                        mean(
                            record.latency_ms
                            for record in successful
                        ),
                        2
                    )
                    if successful
                    else None
                ),

                "generation_tokens": generation_tokens,

                "judge_tokens": judge_tokens,

                "tracked_total_tokens": (
                    generation_tokens + judge_tokens
                )
            })

        # Identify questions successfully completed
        # by every strategy for paired comparisons.
        successful_question_sets = [
            {
                record.question_id
                for record in records
                if (
                    record.strategy == strategy
                    and record.status == "completed"
                )
            }
            for strategy in strategies
        ]

        common_questions = (
            set.intersection(*successful_question_sets)
            if successful_question_sets
            else set()
        )

        return {
            "strategies": summaries,
            "total_operations": len(records),
            "common_successful_question_ids": sorted(
                common_questions
            )
        }