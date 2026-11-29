
import re

from time import perf_counter

from app.models.document import Document

from app.models.document_index import DocumentIndex

from app.pageindex.tree import TreeNode

from app.pageindex.retriever import PageIndexRetriever

from app.llm.client import LLMClient

from app.generation.prompts import PromptBuilder

from app.schemas.chat import TokenUsageResponse

from app.schemas.pageindex import (
    PageIndexSearchRequest,
    PageIndexSearchResponse,
    PageIndexChatResponse,
    PageEvidenceResponse,
    SelectedNodeResponse,
    TraversalStepResponse
)


class PageIndexPipeline:

    @staticmethod
    def search(
        document: Document,
        index: DocumentIndex,
        data: PageIndexSearchRequest
    ) -> PageIndexSearchResponse:

        start_time = perf_counter()

        if index.document_id != document.id:

            raise ValueError(
                "Document index does not match document"
            )

        # Step 1: Restore tree from PostgreSQL JSONB
        root = TreeNode.model_validate(
            index.tree
        )

        # Step 2: Execute reasoning-based retrieval
        result = PageIndexRetriever.search(
            query=data.query,

            root=root,

            file_path=document.file_path,

            beam_width=data.beam_width,

            max_depth=data.max_depth,

            max_pages=data.max_pages,

            max_characters=data.max_characters
        )

        # Step 3: Assign source identifiers
        sources = []

        for position, page in enumerate(
            result.pages,
            start=1
        ):

            sources.append(
                PageEvidenceResponse(
                    source_id=f"S{position}",

                    document_id=document.id,

                    filename=document.filename,

                    page_number=page.page_number,

                    content=page.content,

                    node_ids=page.node_ids,

                    truncated=page.truncated
                )
            )

        latency_ms = (
            perf_counter() - start_time
        ) * 1000

        return PageIndexSearchResponse(
            query=data.query,

            document_id=document.id,

            selected_nodes=[
                SelectedNodeResponse.model_validate(
                    node
                )

                for node in result.selected_nodes
            ],

            sources=sources,

            traversal_steps=[
                TraversalStepResponse.model_validate(
                    step
                )

                for step in result.traversal_steps
            ],

            total_pages_retrieved=len(sources),

            depth_limit_reached=(
                result.depth_limit_reached
            ),

            evidence_limit_reached=(
                result.evidence_limit_reached
            ),

            latency_ms=round(latency_ms, 2)
        )

    @staticmethod
    def build_context(
        sources: list[PageEvidenceResponse]
    ) -> str:

        blocks = []

        for source in sources:

            block = (
                f"[{source.source_id}]\n"

                f"Filename: {source.filename}\n"

                f"Page: {source.page_number}\n"

                f"Partial page: {source.truncated}\n"

                f"Content:\n{source.content}"
            )

            blocks.append(block)

        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def answer(
        document: Document,
        index: DocumentIndex,
        data: PageIndexSearchRequest
    ) -> PageIndexChatResponse:

        total_start = perf_counter()

        # Step 1: Retrieve original PDF evidence
        retrieval = PageIndexPipeline.search(
            document=document,

            index=index,

            data=data
        )

        model = None

        usage = TokenUsageResponse()

        generation_latency = 0.0

        insufficient_evidence = False

        citation_ids_valid = True

        # Step 2: Handle empty evidence
        if not retrieval.sources:

            answer = (
                "I could not find sufficient "
                "information in the selected document "
                "to answer your question."
            )

            insufficient_evidence = True

        else:

            # Step 3: Build grounded context
            context = PageIndexPipeline.build_context(
                retrieval.sources
            )

            messages = PromptBuilder.build(
                question=data.query,

                context=context
            )

            # Step 4: Generate answer
            generation_start = perf_counter()

            response = LLMClient.generate(
                messages=messages
            )

            generation_latency = (
                perf_counter() - generation_start
            ) * 1000

            model = response.model

            usage = TokenUsageResponse(
                prompt_tokens=response.prompt_tokens,

                completion_tokens=(
                    response.completion_tokens
                ),

                total_tokens=response.total_tokens
            )

            answer = response.content

            # Step 5: Handle insufficient evidence
            if answer.strip() == "INSUFFICIENT_EVIDENCE":

                answer = (
                    "The retrieved document pages "
                    "do not contain sufficient evidence "
                    "to answer your question."
                )

                insufficient_evidence = True

            else:

                # Step 6: Validate citation identifiers
                cited_ids = set(
                    re.findall(
                        r"\[(S\d+)\]",
                        answer
                    )
                )

                valid_ids = {
                    source.source_id

                    for source in retrieval.sources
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

                else:

                    for source in retrieval.sources:

                        source.cited = (
                            source.source_id
                            in cited_ids
                        )

        total_latency = (
            perf_counter() - total_start
        ) * 1000

        return PageIndexChatResponse(
            question=data.query,

            answer=answer,

            model=model,

            insufficient_evidence=(
                insufficient_evidence
            ),

            citation_ids_valid=citation_ids_valid,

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