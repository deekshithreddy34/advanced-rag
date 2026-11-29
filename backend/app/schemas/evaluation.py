from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    model_validator
)

from app.evaluation.dataset import (
    EvaluationDataset
)


EvaluationStrategy = Literal[
    "semantic",
    "bm25",
    "hybrid",
    "cross_encoder",
    "hyde",
    "llm_reranked",
    "multi_query",
    "multi_hop"
]


class EvaluationRequest(BaseModel):

    dataset: EvaluationDataset

    strategies: list[EvaluationStrategy] = Field(
        default_factory=lambda: [
            "semantic",
            "bm25",
            "hybrid",
            "cross_encoder"
        ],

        min_length=1,

        max_length=8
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
                "Duplicate evaluation strategies"
            )

        return self


class RetrievalMetricResponse(BaseModel):

    precision: float

    recall: float

    reciprocal_rank: float

    hit_rate: float

    ndcg: float

    f1: float


class QuestionEvaluationResponse(BaseModel):

    question_id: str

    question: str

    category: str

    strategy: str

    actual_strategy: str

    retrieved_pages: list[str]

    relevant_pages: list[str]

    matched_pages: list[str]

    metrics: RetrievalMetricResponse

    latency_ms: float


class EvaluationFailure(BaseModel):

    question_id: str

    error: str


class StrategySummary(BaseModel):

    strategy: str

    total_questions: int

    successful_questions: int

    failed_questions: int

    precision_at_k: float | None

    recall_at_k: float | None

    mrr_at_k: float | None

    hit_rate_at_k: float | None

    ndcg_at_k: float | None

    mean_f1_at_k: float | None

    average_latency_ms: float | None

    p95_latency_ms: float | None

    failures: list[EvaluationFailure]

    question_results: list[
        QuestionEvaluationResponse
    ]


class EvaluationResponse(BaseModel):

    dataset_name: str

    total_questions: int

    k: int

    retrieval_limit: int

    total_latency_ms: float

    summaries: list[StrategySummary]