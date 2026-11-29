from uuid import uuid4

from unittest.mock import patch

from app.retrieval.router import RetrievalRouter

from app.llm.client import LLMError

from app.schemas.adaptive import (
    AdaptiveChatRequest,
    RoutingCapabilities
)


capabilities = RoutingCapabilities(
    vector_available=True,

    hyde_available=True,

    pageindex_available=True,

    pageindex_document_id=uuid4(),

    available_strategies=[
        "bm25",
        "hybrid",
        "hyde",
        "multi_query",
        "multi_hop",
        "pageindex"
    ]
)


test_cases = [
    (
        "What does error AUTH-204 mean?",
        "bm25"
    ),
    (
        "What is JWT authentication?",
        "hybrid"
    ),
    (
        "Compare JWT and OAuth authentication.",
        "multi_query"
    ),
    (
        "Which database is used and what isolation "
        "level does that database use?",
        "multi_hop"
    ),
    (
        "Summarize chapter 3 of the document.",
        "pageindex"
    )
]


for query, expected_strategy in test_cases:

    decision = RetrievalRouter.route(
        data=AdaptiveChatRequest(
            query=query,

            routing_mode="rule_based"
        ),

        capabilities=capabilities
    )

    print("\nQuestion:", query)

    print("Expected:", expected_strategy)

    print("Selected:", decision.strategy)

    assert decision.strategy == expected_strategy


# Test manual strategy selection
decision = RetrievalRouter.route(
    data=AdaptiveChatRequest(
        query="What is authentication?",

        preferred_strategy="hyde"
    ),

    capabilities=capabilities
)

assert decision.strategy == "hyde"

assert decision.method == "manual"

print("\nManual strategy override passed.")


# Test unavailable strategy
limited_capabilities = RoutingCapabilities(
    vector_available=True,

    hyde_available=False,

    pageindex_available=False,

    available_strategies=[
        "bm25",
        "hybrid",
        "multi_query",
        "multi_hop"
    ]
)


try:

    RetrievalRouter.route(
        data=AdaptiveChatRequest(
            query="Summarize the document.",

            preferred_strategy="pageindex"
        ),

        capabilities=limited_capabilities
    )

except ValueError:

    print("Unavailable strategy validation passed.")

else:

    raise AssertionError(
        "Unavailable PageIndex strategy was accepted"
    )


# Test LLM router failure
with patch(
    "app.retrieval.router.settings.OPENROUTER_API_KEY",

    "mock-test-key"
):

    with patch(
        "app.retrieval.router."
        "RetrievalRouter.classify_with_llm",

        side_effect=LLMError(
            "Mock provider failure"
        )
    ):

        decision = RetrievalRouter.route(
            data=AdaptiveChatRequest(
                query="Explain JWT authentication.",

                routing_mode="llm"
            ),

            capabilities=capabilities
        )

        assert decision.strategy == "hybrid"

        assert decision.method == "fallback"


print("LLM routing fallback test passed.")

print("\nAll retrieval router assertions passed.")