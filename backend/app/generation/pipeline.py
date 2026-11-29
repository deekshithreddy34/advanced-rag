import re

from time import perf_counter
from uuid import UUID

from sqlalchemy.orm import Session

from app.llm.client import LLMClient

from app.retrieval.pipeline import RetrievalPipeline

from app.generation.context import (
    ContextBuilder,
    ContextBundle
)

from app.generation.prompts import PromptBuilder

from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    SourceResponse,
    TokenUsageResponse,
    GenerationMetrics
)


class RAGPipeline:

    @staticmethod
    def answer(
        db: Session,
        knowledge_base_id: UUID,
        data: ChatRequest
    ) -> ChatResponse:

        total_start = perf_counter()

        retrieval_start = perf_counter()

        # Step 1: Retrieve document evidence
        results = RetrievalPipeline.search(
            db=db,

            query=data.query,

            knowledge_base_id=knowledge_base_id,

            top_k=data.top_k,

            retrieval_k=data.retrieval_k,

            candidate_k=data.candidate_k,

            rrf_k=data.rrf_k,

            use_reranking=data.use_reranking,

            use_hyde=data.use_hyde,

            reranker_type=data.reranker_type,

            query_mode=data.query_mode,

            max_queries=data.max_queries,

            per_query_k=data.per_query_k
        )

        retrieval_latency = (
            perf_counter() - retrieval_start
        ) * 1000

        # Step 2: Determine actual strategy
        strategy = RetrievalPipeline.get_strategy(
            results
        )

        # Step 3: Build evidence context
        bundle = ContextBuilder.build(
            results=results
        )

        model = None

        usage = TokenUsageResponse()

        generation_latency = 0.0

        cited_ids = set()

        citation_ids_valid = True

        insufficient_evidence = False

        # Step 4: Handle empty evidence
        if not bundle.sources:

            answer = (
                "I could not find sufficient "
                "information in the knowledge base "
                "to answer your question."
            )

            insufficient_evidence = True

        else:

            # Step 5: Build grounded prompt
            messages = PromptBuilder.build(
                question=data.query,
                context=bundle.context
            )

            # Step 6: Generate answer
            generation_start = perf_counter()

            llm_response = LLMClient.generate(
                messages=messages
            )

            generation_latency = (
                perf_counter() - generation_start
            ) * 1000

            model = llm_response.model

            usage = TokenUsageResponse(
                prompt_tokens=llm_response.prompt_tokens,

                completion_tokens=(
                    llm_response.completion_tokens
                ),

                total_tokens=llm_response.total_tokens
            )

            answer = llm_response.content

            # Step 7: Handle insufficient evidence
            if answer.strip() == "INSUFFICIENT_EVIDENCE":

                answer = (
                    "I could not find sufficient "
                    "information in the supplied "
                    "documents to answer your question."
                )

                insufficient_evidence = True

            else:

                # Step 8: Validate citations
                cited_ids = set(
                    re.findall(
                        r"\[(S\d+)\]",
                        answer
                    )
                )

                valid_source_ids = {
                    source.source_id
                    for source in bundle.sources
                }

                citation_ids_valid = (
                    bool(cited_ids)

                    and cited_ids.issubset(
                        valid_source_ids
                    )
                )

                if not citation_ids_valid:

                    answer = (
                        "I could not produce an answer "
                        "with valid document citations."
                    )

                    insufficient_evidence = True

                    cited_ids = set()

        # Step 9: Construct sources
        sources = RAGPipeline.build_sources(
            bundle=bundle,

            cited_ids=cited_ids
        )

        total_latency = (
            perf_counter() - total_start
        ) * 1000

        # Step 10: Return response
        return ChatResponse(
            question=data.query,

            answer=answer,

            model=model,

            strategy=strategy,

            insufficient_evidence=(
                insufficient_evidence
            ),

            citation_ids_valid=citation_ids_valid,

            sources=sources,

            usage=usage,

            metrics=GenerationMetrics(
                retrieval_latency_ms=round(
                    retrieval_latency, 2
                ),

                generation_latency_ms=round(
                    generation_latency, 2
                ),

                total_latency_ms=round(
                    total_latency, 2
                ),

                context_characters=len(
                    bundle.context
                ),

                retrieved_chunks=len(results),

                context_chunks=len(bundle.sources)
            )
        )

    @staticmethod
    def build_sources(
        bundle: ContextBundle,
        cited_ids: set[str]
    ) -> list[SourceResponse]:

        return [
            SourceResponse(
                source_id=source.source_id,

                chunk_id=source.result.chunk_id,

                document_id=source.result.document_id,

                filename=source.result.filename,

                page_number=source.result.page_number,

                chunk_index=source.result.chunk_index,

                content=source.result.content,

                score=source.result.score,

                cited=source.source_id in cited_ids,

                metadata=source.result.metadata
            )

            for source in bundle.sources
        ]