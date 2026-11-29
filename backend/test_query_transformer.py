from app.retrieval.query_transformer import (
    QueryTransformer
)


query = (
    "How does JWT authentication work "
    "and how does Redis prevent revoked "
    "tokens from being reused?"
)


for mode in [
    "rewrite",
    "expand",
    "decompose"
]:

    print("\n" + "=" * 60)

    print("Mode:", mode)

    print("\nOriginal query:")

    print(query)

    generated_queries = QueryTransformer.transform(
        query=query,

        mode=mode,

        max_queries=3
    )

    print("\nGenerated queries:")

    for index, generated_query in enumerate(
        generated_queries,
        start=1
    ):

        print(f"{index}. {generated_query}")

    assert len(generated_queries) <= 3

    normalized = [
        " ".join(q.casefold().split())
        for q in generated_queries
    ]

    assert len(normalized) == len(set(normalized))

    if mode == "rewrite":

        assert len(generated_queries) <= 1

    if not generated_queries:

        print(
            "WARNING: No alternative queries generated."
        )


print("\nAll query validation assertions passed.")