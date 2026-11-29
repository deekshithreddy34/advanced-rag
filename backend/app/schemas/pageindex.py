from uuid import UUID

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator
)

from app.schemas.chat import TokenUsageResponse


class PageIndexSearchRequest(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=2000
    )

    beam_width: int = Field(
        default=3,
        ge=1,
        le=10
    )

    max_depth: int = Field(
        default=8,
        ge=1,
        le=12
    )

    max_pages: int = Field(
        default=10,
        ge=1,
        le=30
    )

    max_characters: int = Field(
        default=20000,
        ge=1000,
        le=40000
    )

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


class SelectedNodeResponse(BaseModel):

    node_id: str

    title: str

    summary: str

    start_index: int

    end_index: int

    model_config = ConfigDict(
        from_attributes=True
    )


class TraversalStepResponse(BaseModel):

    depth: int

    candidate_nodes: list[str]

    selected_nodes: list[str]

    model_config = ConfigDict(
        from_attributes=True
    )


class PageEvidenceResponse(BaseModel):

    source_id: str

    document_id: UUID

    filename: str

    page_number: int

    content: str

    node_ids: list[str]

    truncated: bool = False

    cited: bool = False


class PageIndexSearchResponse(BaseModel):

    query: str

    document_id: UUID

    strategy: str = "pageindex"

    selected_nodes: list[SelectedNodeResponse]

    sources: list[PageEvidenceResponse]

    traversal_steps: list[TraversalStepResponse]

    total_pages_retrieved: int

    depth_limit_reached: bool

    evidence_limit_reached: bool

    latency_ms: float


class PageIndexChatResponse(BaseModel):

    question: str

    answer: str

    model: str | None

    strategy: str = "pageindex"

    insufficient_evidence: bool

    citation_ids_valid: bool

    retrieval: PageIndexSearchResponse

    usage: TokenUsageResponse

    generation_latency_ms: float

    total_latency_ms: float