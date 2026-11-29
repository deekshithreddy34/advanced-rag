from dataclasses import dataclass, field

from pypdf import PdfReader

from app.pageindex.tree import TreeNode

from app.pageindex.selector import NodeSelector


@dataclass
class TraversalStep:

    depth: int

    candidate_nodes: list[str]

    selected_nodes: list[str]


@dataclass
class PageEvidence:

    page_number: int

    content: str

    node_ids: list[str]

    truncated: bool = False


@dataclass
class PageIndexSearchResult:

    selected_nodes: list[TreeNode]

    pages: list[PageEvidence]

    traversal_steps: list[TraversalStep]

    depth_limit_reached: bool = False

    evidence_limit_reached: bool = False


class PageIndexRetriever:

    @staticmethod
    def search_tree(
        query: str,
        root: TreeNode,
        beam_width: int = 3,
        max_depth: int = 8
    ) -> tuple[
        list[TreeNode],
        list[TraversalStep],
        bool
    ]:

        if not query.strip():

            raise ValueError(
                "Query cannot be empty"
            )

        if beam_width <= 0:

            raise ValueError(
                "beam_width must be positive"
            )

        if max_depth <= 0:

            raise ValueError(
                "max_depth must be positive"
            )

        # Start with the root node
        frontier = [root]

        traversal_steps = []

        for depth in range(1, max_depth + 1):

            # Stop when every active node is a leaf
            if all(
                node.is_leaf
                for node in frontier
            ):

                break

            candidates = []

            # Expand parent nodes.
            # Preserve already selected leaf nodes.
            for node in frontier:

                if node.is_leaf:

                    candidates.append(node)

                else:

                    candidates.extend(
                        node.nodes
                    )

            if not candidates:

                frontier = []

                break

            # Ask LLM to select promising nodes
            selected = NodeSelector.select(
                query=query,

                candidates=candidates,

                max_nodes=beam_width
            )

            traversal_steps.append(
                TraversalStep(
                    depth=depth,

                    candidate_nodes=[
                        node.node_id
                        for node in candidates
                    ],

                    selected_nodes=[
                        node.node_id
                        for node in selected
                    ]
                )
            )

            if not selected:

                frontier = []

                break

            # Selected nodes become next frontier
            frontier = selected

        depth_limit_reached = any(
            not node.is_leaf
            for node in frontier
        )

        # Only return fully reached leaf nodes
        selected_leaves = [
            node

            for node in frontier

            if node.is_leaf
        ]

        return (
            selected_leaves,

            traversal_steps,

            depth_limit_reached
        )

    @staticmethod
    def extract_pages(
        file_path: str,
        selected_nodes: list[TreeNode],
        max_pages: int = 10,
        max_characters: int = 20000
    ) -> tuple[list[PageEvidence], bool]:

        if max_pages <= 0:

            raise ValueError(
                "max_pages must be positive"
            )

        if max_characters <= 0:

            raise ValueError(
                "max_characters must be positive"
            )

        if not selected_nodes:

            return [], False

        reader = PdfReader(file_path)

        total_pages = len(reader.pages)

        page_lookup = {}

        # Map selected nodes to physical PDF pages
        for node in selected_nodes:

            if (
                node.start_index < 1

                or node.end_index > total_pages

                or node.start_index > node.end_index
            ):

                raise ValueError(
                    "Invalid document index page range"
                )

            for page_number in range(
                node.start_index,

                node.end_index + 1
            ):

                page_lookup.setdefault(
                    page_number,
                    []
                )

                page_lookup[page_number].append(
                    node.node_id
                )

        evidence = []

        current_length = 0

        evidence_limit_reached = False

        # Dictionary order preserves node priority
        for page_number, node_ids in page_lookup.items():

            if len(evidence) >= max_pages:

                evidence_limit_reached = True

                break

            remaining = (
                max_characters - current_length
            )

            if remaining <= 0:

                evidence_limit_reached = True

                break

            # PDF page access uses zero-based indices
            page = reader.pages[page_number - 1]

            content = (
                page.extract_text() or ""
            ).strip()

            if not content:

                continue

            truncated = len(content) > remaining

            if truncated:

                content = content[:remaining]

                evidence_limit_reached = True

            evidence.append(
                PageEvidence(
                    page_number=page_number,

                    content=content,

                    node_ids=node_ids,

                    truncated=truncated
                )
            )

            current_length += len(content)

        return (
            evidence,

            evidence_limit_reached
        )

    @staticmethod
    def search(
        query: str,
        root: TreeNode,
        file_path: str,
        beam_width: int = 3,
        max_depth: int = 8,
        max_pages: int = 10,
        max_characters: int = 20000
    ) -> PageIndexSearchResult:

        (
            selected_nodes,

            traversal_steps,

            depth_limit_reached
        ) = PageIndexRetriever.search_tree(
            query=query,

            root=root,

            beam_width=beam_width,

            max_depth=max_depth
        )

        (
            pages,

            evidence_limit_reached
        ) = PageIndexRetriever.extract_pages(
            file_path=file_path,

            selected_nodes=selected_nodes,

            max_pages=max_pages,

            max_characters=max_characters
        )

        return PageIndexSearchResult(
            selected_nodes=selected_nodes,

            pages=pages,

            traversal_steps=traversal_steps,

            depth_limit_reached=depth_limit_reached,

            evidence_limit_reached=(
                evidence_limit_reached
            )
        )