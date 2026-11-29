import math

from app.evaluation.metrics import MetricsCalculator


relevance_labels = {
    "A": 3,
    "C": 3,
    "E": 1
}


retrieved_ids = [
    "B",
    "D",
    "A",
    "C",
    "E"
]


metrics = MetricsCalculator.evaluate(
    retrieved_ids=retrieved_ids,

    relevance_labels=relevance_labels,

    k=5
)


print("Precision@5:", metrics.precision)

print("Recall@5:", metrics.recall)

print("Reciprocal Rank:", metrics.reciprocal_rank)

print("Hit Rate:", metrics.hit_rate)

print("nDCG@5:", metrics.ndcg)

print("F1:", metrics.f1)


assert math.isclose(
    metrics.precision,
    0.6
)

assert math.isclose(
    metrics.recall,
    1.0
)

assert math.isclose(
    metrics.reciprocal_rank,
    1 / 3
)

assert metrics.hit_rate == 1.0

assert math.isclose(
    metrics.f1,
    0.75
)

assert 0 <= metrics.ndcg <= 1


# Test ideal ranking
ideal_metrics = MetricsCalculator.evaluate(
    retrieved_ids=["A", "C", "E", "B", "D"],

    relevance_labels=relevance_labels,

    k=5
)

assert math.isclose(
    ideal_metrics.ndcg,
    1.0
)

assert ideal_metrics.reciprocal_rank == 1.0

assert ideal_metrics.ndcg > metrics.ndcg


# Test irrelevant results
irrelevant_metrics = MetricsCalculator.evaluate(
    retrieved_ids=["B", "D"],

    relevance_labels=relevance_labels,

    k=5
)

assert irrelevant_metrics.precision == 0

assert irrelevant_metrics.recall == 0

assert irrelevant_metrics.hit_rate == 0

assert irrelevant_metrics.ndcg == 0


# Test duplicate results
duplicate_metrics = MetricsCalculator.evaluate(
    retrieved_ids=["A", "A", "A"],

    relevance_labels=relevance_labels,

    k=3
)

assert math.isclose(
    duplicate_metrics.recall,
    1 / 3
)


# Test empty retrieval
empty_metrics = MetricsCalculator.evaluate(
    retrieved_ids=[],

    relevance_labels=relevance_labels,

    k=5
)

assert empty_metrics.precision == 0

assert empty_metrics.recall == 0

assert empty_metrics.reciprocal_rank == 0


print("\nAll retrieval metric tests passed.")