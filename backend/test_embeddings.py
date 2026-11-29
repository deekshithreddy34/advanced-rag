import numpy as np

from app.ingestion.embeddings import EmbeddingEngine


texts = [
    "JWT access tokens expire after 15 minutes.",
    "How long does an authentication token remain valid?",
    "PostgreSQL supports database backups."
]


embeddings = EmbeddingEngine.embed_documents(texts)


print(
    "Embedding dimension:",
    EmbeddingEngine.get_dimension()
)

print(
    "Total embeddings:",
    len(embeddings)
)

print(
    "Vector shape:",
    np.array(embeddings).shape
)

print(
    "First 10 values:",
    embeddings[0][:10]
)

print(
    "Vector magnitude:",
    np.linalg.norm(embeddings[0])
)


similarity_1 = np.dot(
    embeddings[0],
    embeddings[1]
)

similarity_2 = np.dot(
    embeddings[0],
    embeddings[2]
)


print("Authentication similarity:", similarity_1)

print("Database similarity:", similarity_2)