from app.vectorstore.chroma import get_collection


collection = get_collection()


print(
    "Total vectors:",
    collection.count()
)


results = collection.get(
    limit=3,
    include=[
        "documents",
        "metadatas",
        "embeddings"
    ]
)


for index, vector_id in enumerate(results["ids"]):

    print("\n" + "=" * 50)

    print("Vector ID:", vector_id)

    print(
        "Metadata:",
        results["metadatas"][index]
    )

    print(
        "Content:",
        results["documents"][index][:200]
    )

    print(
        "Embedding dimension:",
        len(results["embeddings"][index])
    )