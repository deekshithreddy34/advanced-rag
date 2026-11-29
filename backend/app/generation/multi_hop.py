import re

from uuid import UUID

from time import perf_counter

from sqlalchemy.orm import Session

from app.llm.client import LLMClient

from app.retrieval.multi_hop import (
    MultiHopRetriever,
    MultiHopResult
)

from app.generation.context import ContextBuilder

from app.generation.prompts import PromptBuilder

from app.generation.pipeline import RAGPipeline

from app.schemas.chat import TokenUsageResponse

from app.schemas.retrieval import (
    RetrievalResultResponse
)

from app.schemas.multi_hop import (
    MultiHopRequest,
    MultiHopSearchResponse,
    MultiHopChatResponse,
    HopTraceResponse
)


class MultiHopPipeline:

    @staticmethod
    def build_search_response(
        result: MultiHopResult,
        knowledge_base_id: UUID,
        latency_ms: float
    ) -> MultiHopSearchResponse:

        return MultiHopSearchResponse(
            query=result.original_query,

            knowledge_base_id=knowledge_base_id,

            executed_queries=(
                result.executed_queries
            ),

            hops=[
                HopTraceResponse.model_validate(
                    trace
                )

                for trace in result.hops
            ],

            total_hops=len(result.hops),

            total_unique_evidence=(
                result.total_unique_evidence
            ),

            stop_reason=result.stop_reason,

            planner_reports_sufficient=(
                result.planner_reports_sufficient
            ),

            latency_ms=round(latency_ms, 2),

            results=[
                RetrievalResultResponse.model_validate(
                    item
                )

                for item in result.results
            ]
        )

    @staticmethod
    def search(
        db: Session,
        knowledge_base_id: UUID,
        data: MultiHopRequest
    ) -> MultiHopSearchResponse:

        start_time = perf_counter()

        result = MultiHopRetriever.search(
            db=db,

            query=data.query,

            knowledge_base_id=knowledge_base_id,

            max_hops=data.max_hops,

            per_hop_k=data.per_hop_k,

            top_k=data.top_k,

            final_reranking=data.final_reranking
        )

        latency_ms = (
            perf_counter() - start_time
        ) * 1000

        return MultiHopPipeline.build_search_response(
            result=result,

            knowledge_base_id=knowledge_base_id,

            latency_ms=latency_ms
        )

    @staticmethod
    def answer(
        db: Session,
        knowledge_base_id: UUID,
        data: MultiHopRequest
    ) -> MultiHopChatResponse:

        total_start = perf_counter()

        retrieval_start = perf_counter()

        # Step 1: Execute iterative retrieval
        result = MultiHopRetriever.search(
            db=db,

            query=data.query,

            knowledge_base_id=knowledge_base_id,

            max_hops=data.max_hops,

            per_hop_k=data.per_hop_k,

            top_k=data.top_k,

            final_reranking=data.final_reranking
        )

        retrieval_latency = (
            perf_counter() - retrieval_start
        ) * 1000

        retrieval = (
            MultiHopPipeline.build_search_response(
                result=result,

                knowledge_base_id=knowledge_base_id,

                latency_ms=retrieval_latency
            )
        )

        # Step 2: Build original evidence context
        bundle = ContextBuilder.build(
            result.results
        )

        model = None

        usage = TokenUsageResponse()

        generation_latency = 0.0

        cited_ids = set()

        citation_ids_valid = True

        insufficient_evidence = False

        # Step 3: Handle missing evidence
        if not bundle.sources:

            answer = (
                "I could not find sufficient "
                "document evidence to answer "
                "your question."
            )

            insufficient_evidence = True

        else:

            # Step 4: Build grounded messages
            messages = PromptBuilder.build(
                question=data.query,

                context=bundle.context
            )

            # Step 5: Generate final answer
            generation_start = perf_counter()

            llm_response = LLMClient.generate(
                messages=messages
            )

            generation_latency = (
                perf_counter() - generation_start
            ) * 1000

            model = llm_response.model

            usage = TokenUsageResponse(
                prompt_tokens=(
                    llm_response.prompt_tokens
                ),

                completion_tokens=(
                    llm_response.completion_tokens
                ),

                total_tokens=(
                    llm_response.total_tokens
                )
            )

            answer = llm_response.content

            # Step 6: Check evidence sufficiency
            if answer.strip() == "INSUFFICIENT_EVIDENCE":

                answer = (
                    "The retrieved documents do not "
                    "contain sufficient evidence "
                    "to answer your question."
                )

                insufficient_evidence = True

            else:

                # Step 7: Validate citation identifiers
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
                        "I could not generate an answer "
                        "with valid document citations."
                    )

                    insufficient_evidence = True

                    cited_ids = set()

        # Step 8: Construct source responses
        sources = RAGPipeline.build_sources(
            bundle=bundle,

            cited_ids=cited_ids
        )

        total_latency = (
            perf_counter() - total_start
        ) * 1000

        return MultiHopChatResponse(
            question=data.query,

            answer=answer,

            model=model,

            insufficient_evidence=(
                insufficient_evidence
            ),

            citation_ids_valid=citation_ids_valid,

            sources=sources,

            retrieval=retrieval,

            usage=usage,

            generation_latency_ms=round(
                generation_latency,
                2
            ),

            total_latency_ms=round(
                total_latency,
                2
            )
        )