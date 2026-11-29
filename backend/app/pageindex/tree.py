from __future__ import annotations

from pydantic import BaseModel, Field


class TreeNode(BaseModel):

    node_id: str

    title: str

    start_index: int = Field(ge=1)

    end_index: int = Field(ge=1)

    summary: str

    nodes: list[TreeNode] = Field(
        default_factory=list
    )

    @property
    def is_leaf(self) -> bool:

        return len(self.nodes) == 0

    def find_node(
        self,
        node_id: str
    ) -> TreeNode | None:

        if self.node_id == node_id:

            return self

        for child in self.nodes:

            result = child.find_node(node_id)

            if result is not None:

                return result

        return None

    def flatten(self) -> list[TreeNode]:

        result = [self]

        for child in self.nodes:

            result.extend(
                child.flatten()
            )

        return result

    def get_leaf_nodes(self) -> list[TreeNode]:

        if self.is_leaf:

            return [self]

        leaves = []

        for child in self.nodes:

            leaves.extend(
                child.get_leaf_nodes()
            )

        return leaves

    def get_depth(self) -> int:

        if self.is_leaf:

            return 1

        return 1 + max(
            child.get_depth()
            for child in self.nodes
        )