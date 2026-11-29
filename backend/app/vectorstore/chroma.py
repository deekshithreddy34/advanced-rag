from functools import lru_cache
from uuid import UUID

import chromadb

from app.core.config import settings


@lru_cache(maxsize=1)
def get_chroma_client():

    return chromadb.PersistentClient(
        path=settings.CHROMA_PERSIST_DIR
    )


@lru_cache(maxsize=1)
def get_collection():

    client = get_chroma_client()

    return client.get_or_create_collection(
        name=settings.CHROMA_COLLECTION_NAME,
        embedding_function=None,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        }
    )


class ChromaVectorStore:

    @staticmethod
    def upsert(
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict]
    ) -> None:

        if not ids:
            return

        collection = get_collection()

        batch_size = 100

        for start in range(0, len(ids), batch_size):

            end = start + batch_size

            collection.upsert(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end]
            )

    @staticmethod
    def delete_document(
        document_id: UUID
    ) -> None:

        collection = get_collection()

        collection.delete(
            where={
                "document_id": str(document_id)
            }
        )

    @staticmethod
    def count() -> int:

        return get_collection().count()

    @staticmethod
    def search(
        query_embedding: list[float],
        knowledge_base_id: UUID,
        top_k: int = 10
    ) -> list[dict]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        collection = get_collection()

        total_vectors = collection.count()

        if total_vectors == 0:
            return []

        results = collection.query(
            query_embeddings=[query_embedding],

            n_results=min(
                top_k,
                total_vectors
            ),

            where={
                "knowledge_base_id": str(
                    knowledge_base_id
                )
            },

            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        matches = []

        for index, vector_id in enumerate(
            results["ids"][0]
        ):

            distance = results["distances"][0][index]

            similarity = 1.0 - distance

            matches.append({
                "id": vector_id,

                "content": results["documents"][0][index],

                "metadata": results["metadatas"][0][index],

                "distance": float(distance),

                "similarity": float(similarity)
            })

        return matches