from datetime import datetime

from uuid import UUID

from pydantic import (
    BaseModel,
    Field,
    ConfigDict
)

from app.pageindex.tree import TreeNode


class DocumentIndexCreate(BaseModel):

    pages_per_leaf: int = Field(
        default=2,
        ge=1,
        le=10
    )

    branching_factor: int = Field(
        default=4,
        ge=2,
        le=8
    )

    force_rebuild: bool = False


class DocumentIndexResponse(BaseModel):

    id: UUID

    document_id: UUID

    index_type: str

    tree: TreeNode

    total_nodes: int

    tree_depth: int

    pages_per_leaf: int

    branching_factor: int

    created_at: datetime

    updated_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )