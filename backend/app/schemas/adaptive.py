from typing import Literal

from uuid import UUID

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator
)


RoutingStrategy = Literal[
    "bm25",
    "hybrid",
    "hyde",
    "multi_query",
    "multi_hop",
    "pageindex"
]


QueryIntent = Literal[
    "exact_match",
    "factual",
    "semantic",
    "multi_part",
    "multi_hop",
    "document_structure",
    "unknown"
]


class AdaptiveChatRequest(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=2000
    )

    routing_mode: Literal[
        "auto",
        "rule_based",
        "llm"
    ] = "auto"

    preferred_strategy: RoutingStrategy | None = None

    top_k: int = Field(
        default=5,
        ge=1,
        le=10
    )

    enable_fallback: bool = True

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:

        value = value.strip()

        if not value:

            raise ValueError(
                "Query cannot be empty"
            )

        return value


class RoutingCapabilities(BaseModel):

    vector_available: bool

    hyde_available: bool

    pageindex_available: bool

    pageindex_document_id: UUID | None = None

    available_strategies: list[RoutingStrategy]


class RoutingDecision(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    strategy: RoutingStrategy

    intent: QueryIntent

    reason: str = Field(
        min_length=1,
        max_length=1000
    )

    method: Literal[
        "rule_based",
        "llm",
        "manual",
        "fallback"
    ]


class AdaptiveRouteResponse(BaseModel):

    query: str

    decision: RoutingDecision

    capabilities: RoutingCapabilities

    routing_latency_ms: float


class ExecutionAttempt(BaseModel):

    strategy: RoutingStrategy

    actual_strategy: str | None = None

    status: Literal[
        "completed",
        "insufficient_evidence",
        "failed"
    ]

    latency_ms: float

    error: str | None = None


class AdaptiveChatResponse(BaseModel):

    question: str

    answer: str

    model: str | None

    selected_strategy: RoutingStrategy

    executed_strategy: RoutingStrategy

    actual_strategy: str

    routing: RoutingDecision

    capabilities: RoutingCapabilities

    fallback_used: bool

    insufficient_evidence: bool

    citation_ids_valid: bool

    sources: list[dict]

    attempts: list[ExecutionAttempt]

    diagnostics: dict

    usage: dict

    routing_latency_ms: float

    total_latency_ms: float