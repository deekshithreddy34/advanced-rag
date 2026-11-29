from uuid import uuid4

from app.retrieval.semantic import RetrievalResult

from app.retrieval.llm_reranker import LLMReranker


query = (
    "How do I refresh an expired JWT access token?"
)


contents = [
    "PostgreSQL supports database replication.",

    "JWT access tokens expire after 15 minutes.",

    "To refresh an expired access token, "
    "send the refresh token to POST /auth/refresh.",

    "The API supports 100 requests per minute.",

    "The authentication service uses OAuth 2.0."
]


document_id = uuid4()

candidates = []


for index, content in enumerate(contents):

    candidates.append(
        RetrievalResult(
            chunk_id=uuid4(),

            document_id=document_id,

            filename="test.pdf",

            content=content,

            page_number=1,

            chunk_index=index,

            score=0.5,

            metadata={}
        )
    )


results = LLMReranker.rerank(
    query=query,

    candidates=candidates,

    top_k=3
)


print("Query:", query)


for index, result in enumerate(
    results,
    start=1
):

    print("\n" + "=" * 50)

    print("Rank:", index)

    print("Content:", result.content)

    print("Score:", result.score)

    print("Metadata:", result.metadata)


assert len(results) == 3

assert len({
    result.chunk_id
    for result in results
}) == 3

assert all(
    result.chunk_id in {
        candidate.chunk_id
        for candidate in candidates
    }
    for result in results
)


print("\nAll LLM reranking assertions passed.")