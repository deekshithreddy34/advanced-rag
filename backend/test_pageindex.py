
import json

from app.pageindex.builder import (
    PageIndexBuilder
)

from app.pageindex.tree import TreeNode


file_path = input(
    "Enter PDF path: "
).strip().strip('"')


builder = PageIndexBuilder(
    pages_per_leaf=1,

    branching_factor=2
)


tree = builder.build(
    file_path=file_path,

    filename="sample.pdf"
)


print("\nComplete tree:\n")

print(
    json.dumps(
        tree.model_dump(mode="json"),

        indent=4,

        ensure_ascii=False
    )
)


print("\nTree statistics:")

print("Total nodes:", len(tree.flatten()))

print("Tree depth:", tree.get_depth())

print(
    "Leaf nodes:",
    len(tree.get_leaf_nodes())
)


print("\nLeaf node details:")

for node in tree.get_leaf_nodes():

    print("\nNode ID:", node.node_id)

    print("Title:", node.title)

    print(
        "Pages:",
        node.start_index,
        "-",
        node.end_index
    )

    print("Summary:", node.summary)


# Validate unique IDs
nodes = tree.flatten()

assert len({
    node.node_id
    for node in nodes
}) == len(nodes)


# Validate page ranges
assert all(
    node.start_index <= node.end_index

    for node in nodes
)


# Validate recursive lookup
for node in nodes:

    found = tree.find_node(
        node.node_id
    )

    assert found is not None

    assert found.node_id == node.node_id


# Validate JSON serialization
restored_tree = TreeNode.model_validate(
    tree.model_dump(mode="json")
)

assert restored_tree == tree


# Save local copy for inspection
with open(
    "sample_pageindex.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        tree.model_dump(mode="json"),

        file,

        indent=4,

        ensure_ascii=False
    )


print("\nAll tree validation assertions passed.")