from uuid import uuid4

from unittest.mock import patch

from app.retrieval.semantic import RetrievalResult

from app.retrieval.hop_planner import HopDecision

from app.retrieval.multi_hop import MultiHopRetriever


knowledge_base_id = uuid4()


def create_result(content, filename):

    return RetrievalResult(
        chunk_id=uuid4(),

        document_id=uuid4(),

        filename=filename,

        content=content,

        page_number=1,

        chunk_index=0,

        score=8.0,

        metadata={}
    )


chunk_a = create_result(
    "The authentication service uses PostgreSQL.",
    "architecture.pdf"
)


chunk_b = create_result(
    "PostgreSQL is configured with Read Committed.",
    "database-config.pdf"
)


chunk_c = create_result(
    "Read Committed permits non-repeatable reads.",
    "transactions.pdf"
)


query = (
    "Which database does the authentication "
    "service use, what is its isolation level, "
    "and which concurrency anomalies are permitted?"
)


with patch(
    "app.retrieval.multi_hop."
    "MultiHopRetriever.validate_query_budget"
):

    with patch(
        "app.retrieval.multi_hop."
        "RetrievalPipeline.search",

        side_effect=[
            [chunk_a],
            [chunk_a, chunk_b],
            [chunk_b, chunk_c]
        ]

    ) as mock_search:

        with patch(
            "app.retrieval.multi_hop.HopPlanner.decide",

            side_effect=[
                HopDecision(
                    action="search",

                    next_query=(
                        "What isolation level is "
                        "configured for PostgreSQL?"
                    ),

                    reason="Isolation level is missing."
                ),

                HopDecision(
                    action="search",

                    next_query=(
                        "Which anomalies are permitted "
                        "under Read Committed?"
                    ),

                    reason="Concurrency behavior is missing."
                ),

                HopDecision(
                    action="finish",

                    next_query=None,

                    reason="All requested facts found."
                )
            ]

        ) as mock_planner:

            result = MultiHopRetriever.search(
                db=None,

                query=query,

                knowledge_base_id=knowledge_base_id,

                max_hops=3,

                per_hop_k=5,

                top_k=8
            )


for hop in result.hops:

    print("\n" + "=" * 50)

    print("Hop:", hop.hop_number)

    print("Query:", hop.query)

    print("Retrieved:", hop.retrieved_count)

    print("New evidence:", hop.new_evidence_count)

    print(
        "Accumulated evidence:",
        hop.accumulated_evidence_count
    )

    print("Action:", hop.planner_action)

    print("Reason:", hop.planner_reason)


print("\nFinal evidence:")

for evidence in result.results:

    print("-", evidence.content)


print("\nStop reason:", result.stop_reason)


assert mock_search.call_count == 3

assert mock_planner.call_count == 3

assert result.total_unique_evidence == 3

assert len(result.results) == 3

assert result.planner_reports_sufficient is True

assert result.stop_reason == "evidence_sufficient"

assert len(set(result.executed_queries)) == 3

assert mock_search.call_args_list[1].kwargs["query"] == (
    "What isolation level is configured for PostgreSQL?"
)

assert mock_search.call_args_list[2].kwargs["query"] == (
    "Which anomalies are permitted under Read Committed?"
)


print("\nAll multi-hop assertions passed.")