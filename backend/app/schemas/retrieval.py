from uuid import UUID
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator,
    model_validator
)


class RetrievalRequest(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=2000
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=50
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError("Query cannot be empty")

        return value


class HybridRetrievalRequest(RetrievalRequest):

    candidate_k: int | None = Field(
        default=None,
        ge=1,
        le=200
    )

    rrf_k: int = Field(
        default=60,
        ge=1,
        le=1000
    )

    @model_validator(mode="after")
    def validate_candidate_k(self):

        if (
            self.candidate_k is not None
            and self.candidate_k < self.top_k
        ):
            raise ValueError(
                "candidate_k must be at least top_k"
            )

        return self


class RerankRetrievalRequest(
    HybridRetrievalRequest
):

    top_k: int = Field(
        default=3,
        ge=1,
        le=20
    )

    retrieval_k: int = Field(
        default=20,
        ge=1,
        le=100
    )

    @model_validator(mode="after")
    def validate_retrieval_k(self):

        if self.retrieval_k < self.top_k:

            raise ValueError(
                "retrieval_k must be at least top_k"
            )

        if (
            self.candidate_k is not None
            and self.candidate_k < self.retrieval_k
        ):

            raise ValueError(
                "candidate_k must be at least retrieval_k"
            )

        return self


class AdvancedRetrievalRequest(
    RerankRetrievalRequest
):

    use_hyde: bool = False

    use_reranking: bool = True

    reranker_type: Literal[
        "none",
        "cross_encoder",
        "llm"
    ] = "cross_encoder"

    query_mode: Literal[
        "none",
        "rewrite",
        "expand",
        "decompose"
    ] = "none"

    max_queries: int = Field(
        default=3,
        ge=1,
        le=5
    )

    per_query_k: int = Field(
        default=10,
        ge=1,
        le=50
    )


class RetrievalResultResponse(BaseModel):

    chunk_id: UUID

    document_id: UUID

    filename: str

    content: str

    page_number: int | None

    chunk_index: int

    score: float

    metadata: dict

    model_config = ConfigDict(
        from_attributes=True
    )


class RetrievalResponse(BaseModel):

    query: str

    strategy: str

    total_results: int

    latency_ms: float

    results: list[RetrievalResultResponse]