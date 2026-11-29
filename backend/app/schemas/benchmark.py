from datetime import datetime
from uuid import UUID
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    model_validator
)

from app.evaluation.dataset import (
    EvaluationQuestion,
    EvaluationDataset,
    RelevantPage
)


BenchmarkStrategy = Literal[
    "semantic",
    "bm25",
    "hybrid",
    "cross_encoder",
    "hyde",
    "llm_reranked",
    "multi_query",
    "multi_hop",
    "pageindex"
]


class BenchmarkQuestion(EvaluationQuestion):

    expected_answerable: bool = True

    relevant_pages: list[RelevantPage] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_answerability(self):

        if self.expected_answerable:

            if not self.relevant_pages:

                raise ValueError(
                    "Answerable questions require relevant pages"
                )

            if (
                not self.expected_answer
                or not self.expected_answer.strip()
            ):

                raise ValueError(
                    "Answerable questions require an expected answer"
                )

        else:

            if self.relevant_pages:

                raise ValueError(
                    "Unanswerable questions cannot have relevant pages"
                )

            if self.expected_answer is not None:

                raise ValueError(
                    "Unanswerable questions cannot have an expected answer"
                )

        return self


class BenchmarkDataset(EvaluationDataset):

    questions: list[BenchmarkQuestion] = Field(
        min_length=1,
        max_length=100
    )


class BenchmarkRunRequest(BaseModel):

    dataset_id: UUID

    strategies: list[BenchmarkStrategy] = Field(
        default_factory=lambda: [
            "hybrid",
            "cross_encoder"
        ],
        min_length=1,
        max_length=9
    )

    k: int = Field(
        default=5,
        ge=1,
        le=20
    )

    retrieval_limit: int = Field(
        default=20,
        ge=1,
        le=20
    )

    context_max_characters: int = Field(
        default=12000,
        ge=1000,
        le=20000
    )

    @model_validator(mode="after")
    def validate_configuration(self):

        if self.retrieval_limit < self.k:

            raise ValueError(
                "retrieval_limit must be at least k"
            )

        if len(self.strategies) != len(
            set(self.strategies)
        ):

            raise ValueError(
                "Duplicate benchmark strategies"
            )

        return self


class BenchmarkDatasetResponse(BaseModel):

    id: UUID

    knowledge_base_id: UUID

    name: str

    dataset: dict

    created_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )


class BenchmarkRunResponse(BaseModel):

    id: UUID

    dataset_id: UUID

    status: str

    configuration: dict

    dataset_snapshot: dict

    summary: dict

    error_message: str | None

    created_at: datetime

    completed_at: datetime | None

    model_config = ConfigDict(
        from_attributes=True
    )


class BenchmarkResultResponse(BaseModel):

    id: UUID

    run_id: UUID

    question_id: str

    question: str

    strategy: str

    actual_strategy: str | None

    status: str

    answer: str | None

    retrieval_metrics: dict

    answer_metrics: dict

    evidence: list

    diagnostics: dict

    latency_ms: float

    error_message: str | None

    created_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )