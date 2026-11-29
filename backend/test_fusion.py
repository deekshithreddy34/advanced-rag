from uuid import uuid4

from app.retrieval.semantic import RetrievalResult

from app.retrieval.fusion import ReciprocalRankFusion


document_id = uuid4()


def create_result(content, score):

    return RetrievalResult(
        chunk_id=uuid4(),
        document_id=document_id,
        filename="test.pdf",
        content=content,
        page_number=1,
        chunk_index=0,
        score=score,
        metadata={}
    )


chunk_a = create_result(
    "Authentication service",
    0.89
)

chunk_b = create_result(
    "HTTP 429 rate limit error",
    0.81
)

chunk_c = create_result(
    "Token expiration",
    0.74
)

chunk_d = create_result(
    "API rate limiting policy",
    4.12
)


semantic_results = [
    chunk_a,
    chunk_b,
    chunk_c
]


bm25_results = [
    chunk_b,
    chunk_d,
    chunk_a
]


results = ReciprocalRankFusion.fuse(
    ranked_lists={
        "semantic": semantic_results,
        "bm25": bm25_results
    },
    top_k=4,
    k=60
)


for rank, result in enumerate(
    results,
    start=1
):

    print("=" * 50)

    print("Rank:", rank)

    print("Content:", result.content)

    print("RRF score:", result.score)

    print("Metadata:", result.metadata)


assert len(results) == 4

assert results[0].chunk_id == chunk_b.chunk_id

assert len({
    result.chunk_id
    for result in results
}) == len(results)


print("\nAll RRF assertions passed.")