from time import perf_counter

from statistics import mean, median

from uuid import UUID

from app.db.session import SessionLocal

from app.ingestion.embeddings import (
    EmbeddingEngine,
    get_embedding_model
)

from app.retrieval.bm25_cache import bm25_cache

from app.retrieval.hybrid import HybridRetriever


knowledge_base_id = UUID(
    input("Enter knowledge base ID: ").strip()
)

query = "Why was this sample PDF created?"

iterations = 10


def execute_search():

    start = perf_counter()

    with SessionLocal() as db:

        results = HybridRetriever.search(
            db=db,

            query=query,

            knowledge_base_id=knowledge_base_id,

            top_k=5,

            candidate_k=20
        )

    elapsed = (
        perf_counter() - start
    ) * 1000

    return elapsed, results


# Load and warm the model separately.
print("Warming embedding model...")

get_embedding_model()

EmbeddingEngine.embed_documents(
    ["Model warmup"]
)


# ------------------------------------
# Cold-cache benchmark
# ------------------------------------

cold_latencies = []

cold_ranking = None


for _ in range(iterations):

    bm25_cache.clear()

    EmbeddingEngine.clear_cache()

    elapsed, results = execute_search()

    cold_latencies.append(elapsed)

    cold_ranking = [
        result.chunk_id
        for result in results
    ]


# ------------------------------------
# Warm-cache benchmark
# ------------------------------------

bm25_cache.clear()

EmbeddingEngine.clear_cache()

# Populate both caches
execute_search()

warm_latencies = []

warm_ranking = None


for _ in range(iterations):

    elapsed, results = execute_search()

    warm_latencies.append(elapsed)

    warm_ranking = [
        result.chunk_id
        for result in results
    ]


cold_average = mean(cold_latencies)

warm_average = mean(warm_latencies)


print("\n" + "=" * 50)

print("PERFORMANCE BENCHMARK")

print("=" * 50)

print(
    "Cold-cache average:",
    round(cold_average, 2),
    "ms"
)

print(
    "Cold-cache median:",
    round(median(cold_latencies), 2),
    "ms"
)

print(
    "Warm-cache average:",
    round(warm_average, 2),
    "ms"
)

print(
    "Warm-cache median:",
    round(median(warm_latencies), 2),
    "ms"
)

if warm_average > 0:

    print(
        "Speedup:",
        round(
            cold_average / warm_average,
            2
        ),
        "x"
    )

if cold_average > 0:

    print(
        "Time reduction:",
        round(
            (
                1 - warm_average / cold_average
            ) * 100,
            2
        ),
        "%"
    )

print(
    "Ranking unchanged:",
    cold_ranking == warm_ranking
)

print("\nBM25 cache statistics:")

print(bm25_cache.stats())

print("\nEmbedding cache statistics:")

print(EmbeddingEngine.cache_stats())