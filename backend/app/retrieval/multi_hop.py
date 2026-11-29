from uuid import UUID

from dataclasses import dataclass, field, replace

from sqlalchemy.orm import Session

from app.retrieval.semantic import RetrievalResult

from app.retrieval.pipeline import RetrievalPipeline

from app.retrieval.hop_planner import (
    HopPlanner
)

from app.retrieval.reranker import (
    CrossEncoderReranker
)

from app.ingestion.embeddings import (
    get_embedding_model
)


@dataclass
class HopTrace:

    hop_number: int

    query: str

    retrieved_chunk_ids: list[str]

    retrieved_count: int

    new_evidence_count: int

    accumulated_evidence_count: int

    planner_action: str | None = None

    planner_reason: str | None = None

    next_query: str | None = None


@dataclass
class MultiHopResult:

    original_query: str

    results: list[RetrievalResult]

    executed_queries: list[str]

    hops: list[HopTrace]

    stop_reason: str

    planner_reports_sufficient: bool

    total_unique_evidence: int


class MultiHopRetriever:

    @staticmethod
    def normalize_query(
        query: str
    ) -> str:

        return " ".join(
            query.casefold().split()
        )

    @staticmethod
    def validate_query_budget(
        query: str
    ) -> None:

        model = get_embedding_model()

        tokens = model.tokenizer.encode(
            query,

            add_special_tokens=True,

            truncation=False
        )

        if len(tokens) > model.max_seq_length:

            raise ValueError(
                "Query exceeds embedding token limit"
            )

    @staticmethod
    def search(
        db: Session,
        query: str,
        knowledge_base_id: UUID,
        max_hops: int = 3,
        per_hop_k: int = 5,
        top_k: int = 8,
        final_reranking: bool = False
    ) -> MultiHopResult:

        # Step 1: Validate execution limits
        if not query.strip():

            raise ValueError(
                "Query cannot be empty"
            )

        if not 1 <= max_hops <= 5:

            raise ValueError(
                "max_hops must be between 1 and 5"
            )

        if not 1 <= per_hop_k <= 10:

            raise ValueError(
                "per_hop_k must be between 1 and 10"
            )

        if not 1 <= top_k <= 30:

            raise ValueError(
                "top_k must be between 1 and 30"
            )

        MultiHopRetriever.validate_query_budget(
            query
        )

        # Step 2: Initialize execution state
        current_query = query

        executed_queries = []

        seen_queries = set()

        evidence_lookup = {}

        evidence_hops = {}

        hop_results = []

        traces = []

        stop_reason = "max_hops_reached"

        planner_reports_sufficient = False

        # Step 3: Begin iterative retrieval
        for hop_number in range(
            1,
            max_hops + 1
        ):

            normalized = (
                MultiHopRetriever.normalize_query(
                    current_query
                )
            )

            if normalized in seen_queries:

                stop_reason = "duplicate_query"

                break

            seen_queries.add(normalized)

            executed_queries.append(
                current_query
            )

            # Step 4: Execute one retrieval hop
            results = RetrievalPipeline.search(
                db=db,

                query=current_query,

                knowledge_base_id=knowledge_base_id,

                top_k=per_hop_k,

                retrieval_k=max(
                    per_hop_k * 2,
                    20
                ),

                use_reranking=True,

                reranker_type="cross_encoder",

                use_hyde=False,

                query_mode="none"
            )

            hop_results.append(results)

            new_evidence_count = 0

            # Step 5: Accumulate unique evidence
            for rank, result in enumerate(
                results,
                start=1
            ):

                chunk_id = result.chunk_id

                if chunk_id not in evidence_lookup:

                    evidence_lookup[chunk_id] = (
                        result
                    )

                    new_evidence_count += 1

                evidence_hops.setdefault(
                    chunk_id,
                    []
                ).append({
                    "hop_number": hop_number,

                    "query": current_query,

                    "rank": rank,

                    "score": result.score
                })

            trace = HopTrace(
                hop_number=hop_number,

                query=current_query,

                retrieved_chunk_ids=[
                    str(result.chunk_id)
                    for result in results
                ],

                retrieved_count=len(results),

                new_evidence_count=(
                    new_evidence_count
                ),

                accumulated_evidence_count=len(
                    evidence_lookup
                )
            )

            traces.append(trace)

            # Step 6: Ask planner what to do next
            decision = HopPlanner.decide(
                original_query=query,

                previous_queries=executed_queries,

                evidence=list(
                    evidence_lookup.values()
                )
            )

            trace.planner_action = decision.action

            trace.planner_reason = decision.reason

            trace.next_query = decision.next_query

            # Step 7: Handle termination
            if decision.action == "finish":

                if evidence_lookup:

                    planner_reports_sufficient = True

                    stop_reason = "evidence_sufficient"

                else:

                    stop_reason = "no_evidence"

                break

            if decision.action == "stop":

                stop_reason = (
                    "planner_error"
                    if decision.reason == "planner_error"
                    else "planner_stopped"
                )

                break

            if hop_number >= max_hops:

                stop_reason = "max_hops_reached"

                break

            next_query = decision.next_query

            if not next_query:

                stop_reason = "missing_next_query"

                break

            normalized_next = (
                MultiHopRetriever.normalize_query(
                    next_query
                )
            )

            if normalized_next in seen_queries:

                stop_reason = "duplicate_query"

                break

            # Step 8: Prepare the next search
            current_query = next_query

        # Step 9: Select accumulated evidence
        candidates = []

        for chunk_id, result in (
            evidence_lookup.items()
        ):

            candidates.append(
                replace(
                    result,

                    metadata={
                        **result.metadata,

                        "multi_hop": {
                            "retrieved_in": (
                                evidence_hops[chunk_id]
                            ),

                            "hop_match_count": len(
                                evidence_hops[chunk_id]
                            )
                        }
                    }
                )
            )

        candidate_lookup = {
            result.chunk_id: result
            for result in candidates
        }

        # Step 10: Optional final reranking
        if final_reranking and candidates:

            final_results = (
                CrossEncoderReranker.rerank(
                    query=query,

                    candidates=candidates,

                    top_k=top_k
                )
            )

        else:

            # Round-robin selection across hops
            # to retain evidence from different searches.

            final_results = []

            selected_ids = set()

            max_rank = max(
                (
                    len(results)
                    for results in hop_results
                ),
                default=0
            )

            for rank in range(max_rank):

                for results in hop_results:

                    if rank >= len(results):

                        continue

                    chunk_id = results[rank].chunk_id

                    if chunk_id in selected_ids:

                        continue

                    selected_ids.add(chunk_id)

                    final_results.append(
                        candidate_lookup[chunk_id]
                    )

                    if len(final_results) >= top_k:

                        break

                if len(final_results) >= top_k:

                    break

        # Step 11: Return complete execution result
        return MultiHopResult(
            original_query=query,

            results=final_results,

            executed_queries=executed_queries,

            hops=traces,

            stop_reason=stop_reason,

            planner_reports_sufficient=(
                planner_reports_sufficient
            ),

            total_unique_evidence=len(
                evidence_lookup
            )
        )