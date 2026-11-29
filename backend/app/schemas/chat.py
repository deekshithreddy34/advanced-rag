from uuid import UUID

from pydantic import BaseModel

from app.schemas.retrieval import (
    AdvancedRetrievalRequest
)


class ChatRequest(AdvancedRetrievalRequest):

    pass


class SourceResponse(BaseModel):

    source_id: str

    chunk_id: UUID

    document_id: UUID

    filename: str

    page_number: int | None

    chunk_index: int

    content: str

    score: float

    cited: bool

    metadata: dict


class TokenUsageResponse(BaseModel):

    prompt_tokens: int = 0

    completion_tokens: int = 0

    total_tokens: int = 0


class GenerationMetrics(BaseModel):

    retrieval_latency_ms: float

    generation_latency_ms: float

    total_latency_ms: float

    context_characters: int

    retrieved_chunks: int

    context_chunks: int


class ChatResponse(BaseModel):

    question: str

    answer: str

    model: str | None

    strategy: str

    insufficient_evidence: bool

    citation_ids_valid: bool

    sources: list[SourceResponse]

    usage: TokenUsageResponse

    metrics: GenerationMetrics