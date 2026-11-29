import logging

from datetime import datetime, timezone
from time import perf_counter
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from pypdf import PdfReader

from app.core.config import settings

from app.models.document import Document

from app.models.evaluation_dataset import (
    EvaluationDatasetRecord
)

from app.models.evaluation_run import EvaluationRun

from app.models.evaluation_result import EvaluationResult

from app.evaluation.benchmark import BenchmarkEngine

from app.schemas.benchmark import (
    BenchmarkDataset,
    BenchmarkRunRequest
)


logger = logging.getLogger(__name__)


class BenchmarkService:

    @staticmethod
    def validate_dataset(
        db: Session,
        knowledge_base_id: UUID,
        dataset: BenchmarkDataset
    ) -> None:

        document_ids = {
            page.document_id
            for question in dataset.questions
            for page in question.relevant_pages
        }

        documents = list(
            db.scalars(
                select(Document).where(
                    Document.id.in_(document_ids),
                    Document.knowledge_base_id
                    == knowledge_base_id
                )
            ).all()
        )

        document_lookup = {
            document.id: document
            for document in documents
        }

        if set(document_lookup) != document_ids:

            raise ValueError(
                "Dataset references invalid documents"
            )

        page_counts = {
            document.id: len(
                PdfReader(document.file_path).pages
            )
            for document in documents
        }

        for question in dataset.questions:

            for page in question.relevant_pages:

                if (
                    page.page_number
                    > page_counts[page.document_id]
                ):

                    raise ValueError(
                        f"Invalid page reference in {question.id}"
                    )

    @staticmethod
    def create_dataset(
        db: Session,
        knowledge_base_id: UUID,
        data: BenchmarkDataset
    ) -> EvaluationDatasetRecord:

        BenchmarkService.validate_dataset(
            db,
            knowledge_base_id,
            data
        )

        record = EvaluationDatasetRecord(
            knowledge_base_id=knowledge_base_id,
            name=data.name,
            dataset=data.model_dump(mode="json")
        )

        db.add(record)
        db.commit()
        db.refresh(record)

        return record

    @staticmethod
    def list_datasets(
        db: Session,
        knowledge_base_id: UUID
    ) -> list[EvaluationDatasetRecord]:

        return list(
            db.scalars(
                select(EvaluationDatasetRecord)
                .where(
                    EvaluationDatasetRecord.knowledge_base_id
                    == knowledge_base_id
                )
                .order_by(
                    EvaluationDatasetRecord.created_at.desc()
                )
            ).all()
        )

    @staticmethod
    def get_dataset(
        db: Session,
        knowledge_base_id: UUID,
        dataset_id: UUID
    ) -> EvaluationDatasetRecord | None:

        return db.scalar(
            select(EvaluationDatasetRecord).where(
                EvaluationDatasetRecord.id == dataset_id,
                EvaluationDatasetRecord.knowledge_base_id
                == knowledge_base_id
            )
        )

    @staticmethod
    def get_run(
        db: Session,
        knowledge_base_id: UUID,
        run_id: UUID
    ) -> EvaluationRun | None:

        return db.scalar(
            select(EvaluationRun)
            .join(
                EvaluationDatasetRecord,
                EvaluationRun.dataset_id
                == EvaluationDatasetRecord.id
            )
            .where(
                EvaluationRun.id == run_id,
                EvaluationDatasetRecord.knowledge_base_id
                == knowledge_base_id
            )
        )

    @staticmethod
    def list_runs(
        db: Session,
        knowledge_base_id: UUID
    ) -> list[EvaluationRun]:

        return list(
            db.scalars(
                select(EvaluationRun)
                .join(
                    EvaluationDatasetRecord,
                    EvaluationRun.dataset_id
                    == EvaluationDatasetRecord.id
                )
                .where(
                    EvaluationDatasetRecord.knowledge_base_id
                    == knowledge_base_id
                )
                .order_by(
                    EvaluationRun.created_at.desc()
                )
                .limit(100)
            ).all()
        )

    @staticmethod
    def get_results(
        db: Session,
        run_id: UUID,
        limit: int = 100,
        offset: int = 0
    ) -> list[EvaluationResult]:

        return list(
            db.scalars(
                select(EvaluationResult)
                .where(
                    EvaluationResult.run_id == run_id
                )
                .order_by(
                    EvaluationResult.created_at,
                    EvaluationResult.id
                )
                .limit(limit)
                .offset(offset)
            ).all()
        )

    @staticmethod
    def start_run(
        db: Session,
        knowledge_base_id: UUID,
        data: BenchmarkRunRequest
    ) -> EvaluationRun:

        dataset_record = BenchmarkService.get_dataset(
            db,
            knowledge_base_id,
            data.dataset_id
        )

        if dataset_record is None:

            raise ValueError(
                "Benchmark dataset not found"
            )

        dataset = BenchmarkDataset.model_validate(
            dataset_record.dataset
        )

        BenchmarkService.validate_dataset(
            db,
            knowledge_base_id,
            dataset
        )

        total_operations = (
            len(dataset.questions)
            * len(data.strategies)
        )

        # Conservative limit for synchronous execution
        if total_operations > 20:

            raise ValueError(
                "Maximum 20 question-strategy combinations "
                "per synchronous benchmark"
            )

        if (
            "hyde" in data.strategies
            and not settings.HYDE_ENABLED
        ):

            raise ValueError(
                "HyDE must be enabled before benchmarking"
            )

        if "pageindex" in data.strategies:

            BenchmarkEngine.get_pageindex_document(
                db,
                knowledge_base_id
            )

        configuration = data.model_dump(mode="json")

        configuration["environment"] = {
            "llm_model": settings.LLM_MODEL,
            "embedding_model": settings.EMBEDDING_MODEL,
            "reranker_model": settings.RERANK_MODEL,
            "chunk_size": settings.CHUNK_SIZE,
            "chunk_overlap": settings.CHUNK_OVERLAP,
            "chroma_collection": settings.CHROMA_COLLECTION_NAME
        }

        # Step 1: Persist benchmark run
        run = EvaluationRun(
            dataset_id=dataset_record.id,
            status="running",
            configuration=configuration,
            dataset_snapshot=dataset.model_dump(mode="json")
        )

        db.add(run)
        db.commit()
        db.refresh(run)

        run_id = run.id

        total_start = perf_counter()

        try:

            # Step 2: Evaluate each question and strategy
            for question in dataset.questions:

                for strategy in data.strategies:

                    operation_start = perf_counter()

                    try:

                        result = BenchmarkEngine.execute(
                            db=db,
                            knowledge_base_id=knowledge_base_id,
                            question=question,
                            strategy=strategy,
                            config=data
                        )

                        record = EvaluationResult(
                            run_id=run_id,
                            question_id=question.id,
                            question=question.question,
                            strategy=strategy,
                            status="completed",
                            **result
                        )

                    except Exception as exc:

                        db.rollback()

                        logger.exception(
                            "Benchmark failed: run=%s "
                            "question=%s strategy=%s",
                            run_id,
                            question.id,
                            strategy
                        )

                        record = EvaluationResult(
                            run_id=run_id,
                            question_id=question.id,
                            question=question.question,
                            strategy=strategy,
                            status="failed",
                            error_message=type(exc).__name__,
                            latency_ms=round(
                                (
                                    perf_counter()
                                    - operation_start
                                ) * 1000,
                                2
                            )
                        )

                    # Step 3: Commit individual result
                    db.add(record)
                    db.commit()

            # Step 4: Load completed benchmark records
            records = list(
                db.scalars(
                    select(EvaluationResult).where(
                        EvaluationResult.run_id == run_id
                    )
                ).all()
            )

            summary = BenchmarkEngine.summarize(
                records=records,
                strategies=data.strategies
            )

            successful_count = sum(
                record.status == "completed"
                for record in records
            )

            summary["successful_operations"] = (
                successful_count
            )

            summary["failed_operations"] = (
                len(records) - successful_count
            )

            summary["total_latency_ms"] = round(
                (perf_counter() - total_start) * 1000,
                2
            )

            run = db.get(EvaluationRun, run_id)

            if successful_count == 0:

                run.status = "failed"

            elif successful_count < total_operations:

                run.status = "partial"

            else:

                run.status = "completed"

            run.summary = summary

            run.completed_at = datetime.now(
                timezone.utc
            )

            db.commit()
            db.refresh(run)

            return run

        except Exception:

            db.rollback()

            logger.exception(
                "Fatal benchmark execution failure: %s",
                run_id
            )

            run = db.get(EvaluationRun, run_id)

            run.status = "failed"

            run.error_message = (
                "Benchmark execution failed. "
                "Check server logs."
            )

            run.completed_at = datetime.now(
                timezone.utc
            )

            db.commit()

            raise