from uuid import uuid4

from unittest.mock import patch

from app.retrieval.bm25_cache import (
    BM25Cache,
    BM25Index
)

from app.ingestion.embeddings import (
    EmbeddingEngine,
    get_cached_query_embedding
)

from app.llm.client import LLMClient


# ------------------------------------
# Test 1: BM25 cache hit and miss
# ------------------------------------

cache = BM25Cache(max_entries=2)

kb1 = uuid4()

kb2 = uuid4()

kb3 = uuid4()

build_count = 0


def create_index(signature):

    global build_count

    build_count += 1

    return BM25Index(
        signature=signature,

        entries=[],

        tokenized_corpus=[],

        index=None
    )


signature_v1 = ("version-1",)

signature_v2 = ("version-2",)


index1 = cache.get_or_build(
    kb1,

    signature_v1,

    lambda: create_index(signature_v1)
)


index2 = cache.get_or_build(
    kb1,

    signature_v1,

    lambda: create_index(signature_v1)
)


assert index1 is index2

assert build_count == 1

assert cache.stats()["hits"] == 1

assert cache.stats()["misses"] == 1

print("BM25 cache hit test passed.")


# ------------------------------------
# Test 2: Automatic invalidation
# ------------------------------------

index3 = cache.get_or_build(
    kb1,

    signature_v2,

    lambda: create_index(signature_v2)
)


assert index3 is not index1

assert build_count == 2

assert cache.stats()["invalidations"] == 1

print("BM25 invalidation test passed.")


# ------------------------------------
# Test 3: LRU eviction
# ------------------------------------

cache.get_or_build(
    kb2,

    signature_v1,

    lambda: create_index(signature_v1)
)


cache.get_or_build(
    kb3,

    signature_v1,

    lambda: create_index(signature_v1)
)


assert cache.stats()["size"] == 2

assert cache.stats()["evictions"] == 1

print("BM25 LRU eviction test passed.")


# ------------------------------------
# Test 4: Embedding cache
# ------------------------------------

get_cached_query_embedding.cache_clear()


with patch(
    "app.ingestion.embeddings."
    "EmbeddingEngine.embed_documents",

    return_value=[[0.1, 0.2, 0.3]]
) as mock_embed:

    vector1 = get_cached_query_embedding(
        "What is JWT?"
    )

    vector2 = get_cached_query_embedding(
        "What is JWT?"
    )

    assert vector1 == vector2

    assert mock_embed.call_count == 1


get_cached_query_embedding.cache_clear()

print("Embedding cache test passed.")


# ------------------------------------
# Test 5: Shared HTTP client
# ------------------------------------

client1 = LLMClient.get_client()

client2 = LLMClient.get_client()

assert client1 is client2

LLMClient.close()

assert client1.is_closed

print("HTTP client reuse test passed.")


print("\nAll performance tests passed.")