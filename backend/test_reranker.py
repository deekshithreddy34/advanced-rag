from uuid import uuid4

from app.retrieval.semantic import RetrievalResult

from app.retrieval.reranker import CrossEncoderReranker


query = "How do I refresh an expired JWT access token?"


document_id = uuid4()


contents = [
    "PostgreSQL supports database replication.",

    "JWT access tokens expire after 15 minutes.",

    "To refresh an expired access token, send "
    "the refresh token to POST /auth/refresh.",

    "The API supports 100 requests per minute.",

    "The authentication service uses OAuth 2.0."
]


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


results = CrossEncoderReranker.rerank(
    query=query,
    candidates=candidates,
    top_k=3
)


print("Query:", query)


for rank, result in enumerate(
    results,
    start=1
):

    print("\n" + "=" * 50)

    print("Rank:", rank)

    print("Content:", result.content)

    print("Score:", result.score)

    print("Metadata:", result.metadata)


assert len(results) == 3

assert all(
    results[i].score >= results[i + 1].score
    for i in range(len(results) - 1)
)


print("\nReranker assertions passed.")
