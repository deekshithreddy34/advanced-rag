from uuid import UUID

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator
)

from app.schemas.chat import (
    SourceResponse,
    TokenUsageResponse
)

from app.schemas.retrieval import (
    RetrievalResultResponse
)


class MultiHopRequest(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=2000
    )

    max_hops: int = Field(
        default=3,
        ge=1,
        le=5
    )

    per_hop_k: int = Field(
        default=5,
        ge=1,
        le=10
    )

    top_k: int = Field(
        default=8,
        ge=1,
        le=30
    )

    final_reranking: bool = False

    @field_validator("query")
    @classmethod
    def validate_query(
        cls,
        value: str
    ) -> str:

        value = value.strip()

        if not value:

            raise ValueError(
                "Query cannot be empty"
            )

        return value


class HopTraceResponse(BaseModel):

    hop_number: int

    query: str

    retrieved_chunk_ids: list[str]

    retrieved_count: int

    new_evidence_count: int

    accumulated_evidence_count: int

    planner_action: str | None

    planner_reason: str | None

    next_query: str | None

    model_config = ConfigDict(
        from_attributes=True
    )


class MultiHopSearchResponse(BaseModel):

    query: str

    knowledge_base_id: UUID

    strategy: str = "multi_hop"

    executed_queries: list[str]

    hops: list[HopTraceResponse]

    total_hops: int

    total_unique_evidence: int

    stop_reason: str

    planner_reports_sufficient: bool

    latency_ms: float

    results: list[RetrievalResultResponse]


class MultiHopChatResponse(BaseModel):

    question: str

    answer: str

    model: str | None

    strategy: str = "multi_hop"

    insufficient_evidence: bool

    citation_ids_valid: bool

    sources: list[SourceResponse]

    retrieval: MultiHopSearchResponse

    usage: TokenUsageResponse

    generation_latency_ms: float

    total_latency_ms: float