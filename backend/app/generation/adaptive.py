import re
import logging

from time import perf_counter

from uuid import UUID

from sqlalchemy.orm import Session

from app.core.config import settings

from app.models.document import Document

from app.services.document_index import (
    DocumentIndexService
)

from app.llm.client import (
    LLMClient,
    LLMError
)

from app.retrieval.router import RetrievalRouter

from app.retrieval.bm25 import BM25Retriever

from app.generation.context import ContextBuilder

from app.generation.prompts import PromptBuilder

from app.generation.pipeline import RAGPipeline

from app.generation.multi_hop import (
    MultiHopPipeline
)

from app.pageindex.pipeline import (
    PageIndexPipeline
)

from app.schemas.chat import (
    ChatRequest,
    TokenUsageResponse
)

from app.schemas.multi_hop import MultiHopRequest

from app.schemas.pageindex import (
    PageIndexSearchRequest
)

from app.schemas.adaptive import (
    AdaptiveChatRequest,
    AdaptiveChatResponse,
    AdaptiveRouteResponse,
    RoutingCapabilities,
    ExecutionAttempt
)


logger = logging.getLogger(__name__)


class AdaptiveRAGPipeline:

    @staticmethod
    def preview_route(
        db: Session,
        knowledge_base_id: UUID,
        data: AdaptiveChatRequest
    ) -> AdaptiveRouteResponse:

        start = perf_counter()

        capabilities = RetrievalRouter.get_capabilities(
            db=db,

            knowledge_base_id=knowledge_base_id
        )

        # Release the read transaction before
        # performing external LLM classification.
        db.rollback()

        decision = RetrievalRouter.route(
            data=data,

            capabilities=capabilities
        )

        latency = (
            perf_counter() - start
        ) * 1000

        return AdaptiveRouteResponse(
            query=data.query,

            decision=decision,

            capabilities=capabilities,

            routing_latency_ms=round(latency, 2)
        )

    @staticmethod
    def answer_with_bm25(
        db: Session,
        knowledge_base_id: UUID,
        data: AdaptiveChatRequest
    ) -> dict:

        results = BM25Retriever.search(
            db=db,

            query=data.query,

            knowledge_base_id=knowledge_base_id,

            top_k=data.top_k
        )

        db.rollback()

        bundle = ContextBuilder.build(
            results=results
        )

        model = None

        usage = TokenUsageResponse()

        cited_ids = set()

        insufficient_evidence = False

        citation_ids_valid = True

        if not bundle.sources:

            answer = (
                "I could not find sufficient information "
                "in the supplied documents."
            )

            insufficient_evidence = True

        else:

            response = LLMClient.generate(
                messages=PromptBuilder.build(
                    question=data.query,

                    context=bundle.context
                )
            )

            answer = response.content

            model = response.model

            usage = TokenUsageResponse(
                prompt_tokens=response.prompt_tokens,

                completion_tokens=(
                    response.completion_tokens
                ),

                total_tokens=response.total_tokens
            )

            if answer.strip() == "INSUFFICIENT_EVIDENCE":

                answer = (
                    "I could not find sufficient information "
                    "in the supplied documents."
                )

                insufficient_evidence = True

            else:

                cited_ids = set(
                    re.findall(
                        r"\[(S\d+)\]",
                        answer
                    )
                )

                valid_ids = {
                    source.source_id

                    for source in bundle.sources
                }

                citation_ids_valid = (
                    bool(cited_ids)
                    and cited_ids.issubset(valid_ids)
                )

                if not citation_ids_valid:

                    answer = (
                        "I could not produce an answer "
                        "with valid document citations."
                    )

                    insufficient_evidence = True

                    cited_ids = set()

        sources = RAGPipeline.build_sources(
            bundle=bundle,

            cited_ids=cited_ids
        )

        return {
            "answer": answer,

            "model": model,

            "actual_strategy": "bm25",

            "insufficient_evidence": (
                insufficient_evidence
            ),

            "citation_ids_valid": (
                citation_ids_valid
            ),

            "sources": [
                source.model_dump(mode="json")

                for source in sources
            ],

            "usage": usage.model_dump(mode="json"),

            "diagnostics": {
                "retrieved_chunks": len(results),

                "context_chunks": len(bundle.sources)
            }
        }

    @staticmethod
    def execute_strategy(
        db: Session,
        knowledge_base_id: UUID,
        strategy: str,
        data: AdaptiveChatRequest,
        capabilities: RoutingCapabilities
    ) -> dict:

        if strategy not in capabilities.available_strategies:

            raise ValueError(
                "Retrieval strategy is unavailable"
            )

        # Strategy 1: BM25
        if strategy == "bm25":

            return AdaptiveRAGPipeline.answer_with_bm25(
                db=db,

                knowledge_base_id=knowledge_base_id,

                data=data
            )

        # Strategy 2: Multi-hop
        if strategy == "multi_hop":

            response = MultiHopPipeline.answer(
                db=db,

                knowledge_base_id=knowledge_base_id,

                data=MultiHopRequest(
                    query=data.query,

                    max_hops=3,

                    per_hop_k=5,

                    top_k=data.top_k,

                    final_reranking=False
                )
            )

            return {
                "answer": response.answer,

                "model": response.model,

                "actual_strategy": response.strategy,

                "insufficient_evidence": (
                    response.insufficient_evidence
                ),

                "citation_ids_valid": (
                    response.citation_ids_valid
                ),

                "sources": [
                    source.model_dump(mode="json")

                    for source in response.sources
                ],

                "usage": response.usage.model_dump(
                    mode="json"
                ),

                "diagnostics": (
                    response.retrieval.model_dump(
                        mode="json"
                    )
                )
            }

        # Strategy 3: PageIndex
        if strategy == "pageindex":

            document_id = (
                capabilities.pageindex_document_id
            )

            if document_id is None:

                raise ValueError(
                    "PageIndex document unavailable"
                )

            document = db.get(
                Document,
                document_id
            )

            if (
                document is None

                or document.knowledge_base_id
                != knowledge_base_id
            ):

                raise ValueError(
                    "PageIndex document not found"
                )

            index = (
                DocumentIndexService.get_by_document(
                    db=db,

                    document_id=document_id
                )
            )

            if index is None:

                raise ValueError(
                    "PageIndex tree not found"
                )

            db.expunge(document)

            db.expunge(index)

            db.rollback()

            response = PageIndexPipeline.answer(
                document=document,

                index=index,

                data=PageIndexSearchRequest(
                    query=data.query,

                    beam_width=3,

                    max_depth=8,

                    max_pages=data.top_k,

                    max_characters=(
                        settings.MAX_CONTEXT_CHARACTERS
                    )
                )
            )

            return {
                "answer": response.answer,

                "model": response.model,

                "actual_strategy": response.strategy,

                "insufficient_evidence": (
                    response.insufficient_evidence
                ),

                "citation_ids_valid": (
                    response.citation_ids_valid
                ),

                "sources": [
                    source.model_dump(mode="json")

                    for source in response.retrieval.sources
                ],

                "usage": response.usage.model_dump(
                    mode="json"
                ),

                "diagnostics": (
                    response.retrieval.model_dump(
                        mode="json"
                    )
                )
            }

        # Strategies 4–6:
        # Hybrid, HyDE and multi-query
        if strategy not in {
            "hybrid",
            "hyde",
            "multi_query"
        }:

            raise ValueError(
                "Unsupported adaptive retrieval strategy"
            )

        response = RAGPipeline.answer(
            db=db,

            knowledge_base_id=knowledge_base_id,

            data=ChatRequest(
                query=data.query,

                top_k=data.top_k,

                retrieval_k=20,

                candidate_k=40,

                rrf_k=60,

                use_reranking=True,

                reranker_type="cross_encoder",

                use_hyde=(strategy == "hyde"),

                query_mode=(
                    "decompose"
                    if strategy == "multi_query"
                    else "none"
                ),

                max_queries=3,

                per_query_k=10
            )
        )

        return {
            "answer": response.answer,

            "model": response.model,

            "actual_strategy": response.strategy,

            "insufficient_evidence": (
                response.insufficient_evidence
            ),

            "citation_ids_valid": (
                response.citation_ids_valid
            ),

            "sources": [
                source.model_dump(mode="json")

                for source in response.sources
            ],

            "usage": response.usage.model_dump(
                mode="json"
            ),

            "diagnostics": (
                response.metrics.model_dump(
                    mode="json"
                )
            )
        }

    @staticmethod
    def answer(
        db: Session,
        knowledge_base_id: UUID,
        data: AdaptiveChatRequest
    ) -> AdaptiveChatResponse:

        total_start = perf_counter()

        # Step 1: Select retrieval strategy
        routing = AdaptiveRAGPipeline.preview_route(
            db=db,

            knowledge_base_id=knowledge_base_id,

            data=data
        )

        selected_strategy = routing.decision.strategy

        capabilities = routing.capabilities

        attempts = []

        fallback_used = False

        tracked_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0
        }

        # Step 2: Define allowed execution sequence
        execution_strategies = [
            selected_strategy
        ]

        if (
            data.enable_fallback

            and selected_strategy != "hybrid"

            and "hybrid"
            in capabilities.available_strategies
        ):

            execution_strategies.append("hybrid")

        result = None

        executed_strategy = selected_strategy

        # Step 3: Execute selected strategy
        for position, strategy in enumerate(
            execution_strategies
        ):

            executed_strategy = strategy

            if position > 0:

                fallback_used = True

            attempt_start = perf_counter()

            try:

                result = (
                    AdaptiveRAGPipeline.execute_strategy(
                        db=db,

                        knowledge_base_id=knowledge_base_id,

                        strategy=strategy,

                        data=data,

                        capabilities=capabilities
                    )
                )

                for key in tracked_usage:

                    tracked_usage[key] += (
                        result["usage"].get(key, 0)
                    )

                status = (
                    "insufficient_evidence"

                    if result["insufficient_evidence"]

                    else "completed"
                )

                attempts.append(
                    ExecutionAttempt(
                        strategy=strategy,

                        actual_strategy=(
                            result["actual_strategy"]
                        ),

                        status=status,

                        latency_ms=round(
                            (
                                perf_counter()
                                - attempt_start
                            ) * 1000,

                            2
                        )
                    )
                )

                db.rollback()

                if not result["insufficient_evidence"]:

                    break

            except LLMError:

                db.rollback()

                attempts.append(
                    ExecutionAttempt(
                        strategy=strategy,

                        status="failed",

                        error="LLMError",

                        latency_ms=round(
                            (
                                perf_counter()
                                - attempt_start
                            ) * 1000,

                            2
                        )
                    )
                )

                if position == len(execution_strategies) - 1:

                    # If an earlier strategy produced a
                    # response, preserve it.
                    if result is not None:

                        executed_strategy = (
                            execution_strategies[position - 1]
                        )

                        break

                    raise

                logger.warning(
                    "Adaptive strategy failed: %s",

                    strategy
                )

        if result is None:

            raise LLMError(
                "Unable to execute adaptive retrieval"
            )

        total_latency = (
            perf_counter() - total_start
        ) * 1000

        return AdaptiveChatResponse(
            question=data.query,

            answer=result["answer"],

            model=result["model"],

            selected_strategy=selected_strategy,

            executed_strategy=executed_strategy,

            actual_strategy=result["actual_strategy"],

            routing=routing.decision,

            capabilities=capabilities,

            fallback_used=fallback_used,

            insufficient_evidence=(
                result["insufficient_evidence"]
            ),

            citation_ids_valid=(
                result["citation_ids_valid"]
            ),

            sources=result["sources"],

            attempts=attempts,

            diagnostics=result["diagnostics"],

            usage=tracked_usage,

            routing_latency_ms=(
                routing.routing_latency_ms
            ),

            total_latency_ms=round(
                total_latency,
                2
            )
        )