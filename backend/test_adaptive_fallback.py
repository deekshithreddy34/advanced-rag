from uuid import uuid4

from unittest.mock import patch, MagicMock

from app.generation.adaptive import (
    AdaptiveRAGPipeline
)

from app.schemas.adaptive import (
    AdaptiveChatRequest,
    AdaptiveRouteResponse,
    RoutingCapabilities,
    RoutingDecision
)


query = "What does error AUTH-204 mean?"


capabilities = RoutingCapabilities(
    vector_available=True,

    hyde_available=False,

    pageindex_available=False,

    available_strategies=[
        "bm25",
        "hybrid"
    ]
)


routing = AdaptiveRouteResponse(
    query=query,

    decision=RoutingDecision(
        strategy="bm25",

        intent="exact_match",

        reason="Exact error identifier detected.",

        method="rule_based"
    ),

    capabilities=capabilities,

    routing_latency_ms=1.0
)


bm25_response = {
    "answer": "Insufficient evidence.",

    "model": None,

    "actual_strategy": "bm25",

    "insufficient_evidence": True,

    "citation_ids_valid": True,

    "sources": [],

    "usage": {},

    "diagnostics": {}
}


hybrid_response = {
    "answer": "AUTH-204 indicates an expired token [S1].",

    "model": "mock-model",

    "actual_strategy": "hybrid_reranked",

    "insufficient_evidence": False,

    "citation_ids_valid": True,

    "sources": [
        {
            "source_id": "S1",

            "content": (
                "AUTH-204 indicates an expired token."
            )
        }
    ],

    "usage": {
        "prompt_tokens": 100,

        "completion_tokens": 20,

        "total_tokens": 120
    },

    "diagnostics": {}
}


with patch(
    "app.generation.adaptive."
    "AdaptiveRAGPipeline.preview_route",

    return_value=routing
):

    with patch(
        "app.generation.adaptive."
        "AdaptiveRAGPipeline.execute_strategy",

        side_effect=[
            bm25_response,
            hybrid_response
        ]
    ) as mock_execute:

        result = AdaptiveRAGPipeline.answer(
            db=MagicMock(),

            knowledge_base_id=uuid4(),

            data=AdaptiveChatRequest(
                query=query,

                enable_fallback=True
            )
        )


assert result.selected_strategy == "bm25"

assert result.executed_strategy == "hybrid"

assert result.fallback_used is True

assert result.insufficient_evidence is False

assert len(result.attempts) == 2

assert mock_execute.call_count == 2


print(result.model_dump_json(indent=4))

print("\nAdaptive fallback test passed.")