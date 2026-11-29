from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    model_validator
)

from app.schemas.chat import TokenUsageResponse


EvidenceVerdict = Literal[
    "supported",
    "unsupported",
    "contradicted"
]


class EvaluationSource(BaseModel):

    source_id: str = Field(
        pattern=r"^S[1-9]\d*$"
    )

    content: str = Field(
        min_length=1,
        max_length=40000
    )

    filename: str | None = None

    page_number: int | None = None


class AnswerEvaluationRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    answer: str = Field(
        min_length=1,
        max_length=20000
    )

    sources: list[EvaluationSource] = Field(
        default_factory=list,
        max_length=30
    )

    expected_answer: str | None = Field(
        default=None,
        max_length=20000
    )

    expected_answerable: bool | None = None

    @model_validator(mode="after")
    def validate_request(self):

        source_ids = [
            source.source_id
            for source in self.sources
        ]

        if len(source_ids) != len(set(source_ids)):

            raise ValueError(
                "Duplicate source identifiers"
            )

        if not self.question.strip():

            raise ValueError(
                "Question cannot be empty"
            )

        if not self.answer.strip():

            raise ValueError(
                "Answer cannot be empty"
            )

        if (
            self.expected_answerable is False
            and self.expected_answer
        ):

            raise ValueError(
                "Unanswerable questions should not "
                "contain an expected factual answer"
            )

        return self


class ClaimEvaluation(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    claim: str = Field(min_length=1)

    answer_span: str = Field(min_length=1)

    verdict: EvidenceVerdict

    cited_source_ids: list[str]

    supporting_source_ids: list[str]

    citation_supported: bool

    explanation: str


class JudgeResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    claims: list[ClaimEvaluation]

    relevance_grade: int = Field(
        ge=0,
        le=4
    )

    completeness_grade: int = Field(
        ge=0,
        le=4
    )

    correctness_grade: int | None = Field(
        ge=0,
        le=4
    )

    abstained: bool

    explanation: str


class AnswerMetricsResponse(BaseModel):

    total_claims: int

    supported_claims: int

    unsupported_claims: int

    contradicted_claims: int

    faithfulness: float | None

    unsupported_claim_rate: float | None

    contradiction_rate: float | None

    ungrounded_claim_rate: float | None

    answer_relevance: float

    answer_completeness: float

    answer_correctness: float | None

    citation_correctness: float | None

    citation_completeness: float | None

    invalid_citation_ids: list[str]

    abstention_correctness: float | None


class AnswerEvaluationResponse(BaseModel):

    question: str

    answer: str

    expected_answer: str | None

    judge_model: str

    metrics: AnswerMetricsResponse

    claims: list[ClaimEvaluation]

    abstained: bool

    explanation: str

    usage: TokenUsageResponse

    latency_ms: float