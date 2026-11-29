from unittest.mock import patch

from app.pageindex.tree import TreeNode

from app.pageindex.retriever import PageIndexRetriever


jwt_node = TreeNode(
    node_id="0002",

    title="JWT authentication",

    start_index=1,

    end_index=5,

    summary="JWT validation and authentication."
)


refresh_node = TreeNode(
    node_id="0003",

    title="Refresh tokens",

    start_index=6,

    end_index=10,

    summary="Refresh token rotation."
)


auth_node = TreeNode(
    node_id="0001",

    title="Authentication",

    start_index=1,

    end_index=10,

    summary="Authentication and token management.",

    nodes=[
        jwt_node,
        refresh_node
    ]
)


database_node = TreeNode(
    node_id="0004",

    title="Database",

    start_index=11,

    end_index=20,

    summary="Database schema and transactions."
)


root = TreeNode(
    node_id="root",

    title="Engineering Documentation",

    start_index=1,

    end_index=20,

    summary="Technical engineering documentation.",

    nodes=[
        auth_node,
        database_node
    ]
)


# Simulate the LLM selecting:
# Authentication -> Refresh tokens
with patch(
    "app.pageindex.retriever.NodeSelector.select",

    side_effect=[
        [auth_node],
        [refresh_node]
    ]
) as mock_selector:

    (
        selected_nodes,
        steps,
        depth_limit_reached
    ) = PageIndexRetriever.search_tree(
        query="How does refresh token rotation work?",

        root=root,

        beam_width=2,

        max_depth=5
    )


assert len(selected_nodes) == 1

assert selected_nodes[0].node_id == "0003"

assert len(steps) == 2

assert mock_selector.call_count == 2

assert depth_limit_reached is False


print("Selected node:", selected_nodes[0].title)

print(
    "Selected pages:",
    selected_nodes[0].start_index,
    "-",
    selected_nodes[0].end_index
)


for step in steps:

    print("\nDepth:", step.depth)

    print("Candidates:", step.candidate_nodes)

    print("Selected:", step.selected_nodes)


print("\nAll traversal assertions passed.")