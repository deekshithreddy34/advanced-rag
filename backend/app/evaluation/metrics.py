import math

from dataclasses import dataclass


@dataclass
class RetrievalMetrics:

    precision: float

    recall: float

    reciprocal_rank: float

    hit_rate: float

    ndcg: float

    f1: float


class MetricsCalculator:

    @staticmethod
    def validate_k(k: int) -> None:

        if k <= 0:

            raise ValueError(
                "K must be positive"
            )

    @staticmethod
    def prepare_ranking(
        retrieved_ids: list[str],
        k: int
    ) -> list[str]:

        MetricsCalculator.validate_k(k)

        # Remove duplicate identifiers while
        # preserving the original ranking.
        unique_ids = list(
            dict.fromkeys(retrieved_ids)
        )

        return unique_ids[:k]

    @staticmethod
    def precision_at_k(
        retrieved_ids: list[str],
        relevant_ids: set[str],
        k: int
    ) -> float:

        ranking = MetricsCalculator.prepare_ranking(
            retrieved_ids,
            k
        )

        relevant_count = sum(
            item_id in relevant_ids

            for item_id in ranking
        )

        return relevant_count / k

    @staticmethod
    def recall_at_k(
        retrieved_ids: list[str],
        relevant_ids: set[str],
        k: int
    ) -> float:

        ranking = MetricsCalculator.prepare_ranking(
            retrieved_ids,
            k
        )

        if not relevant_ids:

            return 0.0

        relevant_count = sum(
            item_id in relevant_ids

            for item_id in ranking
        )

        return relevant_count / len(relevant_ids)

    @staticmethod
    def reciprocal_rank(
        retrieved_ids: list[str],
        relevant_ids: set[str],
        k: int
    ) -> float:

        ranking = MetricsCalculator.prepare_ranking(
            retrieved_ids,
            k
        )

        for rank, item_id in enumerate(
            ranking,
            start=1
        ):

            if item_id in relevant_ids:

                return 1.0 / rank

        return 0.0

    @staticmethod
    def hit_at_k(
        retrieved_ids: list[str],
        relevant_ids: set[str],
        k: int
    ) -> float:

        ranking = MetricsCalculator.prepare_ranking(
            retrieved_ids,
            k
        )

        return float(
            any(
                item_id in relevant_ids

                for item_id in ranking
            )
        )

    @staticmethod
    def dcg(
        relevance_scores: list[int]
    ) -> float:

        return sum(
            (2 ** relevance - 1)
            / math.log2(position + 2)

            for position, relevance in enumerate(
                relevance_scores
            )
        )

    @staticmethod
    def ndcg_at_k(
        retrieved_ids: list[str],
        relevance_labels: dict[str, int],
        k: int
    ) -> float:

        ranking = MetricsCalculator.prepare_ranking(
            retrieved_ids,
            k
        )

        if any(
            not isinstance(grade, int)
            or grade < 0
            or grade > 3

            for grade in relevance_labels.values()
        ):

            raise ValueError(
                "Relevance grades must be between 0 and 3"
            )

        # Convert retrieved IDs to relevance grades.
        actual_relevance = [
            relevance_labels.get(item_id, 0)

            for item_id in ranking
        ]

        # Construct the best possible relevance ranking.
        ideal_relevance = sorted(
            relevance_labels.values(),

            reverse=True
        )[:k]

        actual_dcg = MetricsCalculator.dcg(
            actual_relevance
        )

        ideal_dcg = MetricsCalculator.dcg(
            ideal_relevance
        )

        if ideal_dcg == 0:

            return 0.0

        return actual_dcg / ideal_dcg

    @staticmethod
    def f1_score(
        precision: float,
        recall: float
    ) -> float:

        if precision + recall == 0:

            return 0.0

        return (
            2 * precision * recall
            / (precision + recall)
        )

    @staticmethod
    def evaluate(
        retrieved_ids: list[str],
        relevance_labels: dict[str, int],
        k: int = 5
    ) -> RetrievalMetrics:

        relevant_ids = {
            item_id

            for item_id, grade in (
                relevance_labels.items()
            )

            if grade > 0
        }

        precision = MetricsCalculator.precision_at_k(
            retrieved_ids,
            relevant_ids,
            k
        )

        recall = MetricsCalculator.recall_at_k(
            retrieved_ids,
            relevant_ids,
            k
        )

        reciprocal_rank = (
            MetricsCalculator.reciprocal_rank(
                retrieved_ids,
                relevant_ids,
                k
            )
        )

        hit_rate = MetricsCalculator.hit_at_k(
            retrieved_ids,
            relevant_ids,
            k
        )

        ndcg = MetricsCalculator.ndcg_at_k(
            retrieved_ids,
            relevance_labels,
            k
        )

        f1 = MetricsCalculator.f1_score(
            precision,
            recall
        )

        return RetrievalMetrics(
            precision=precision,

            recall=recall,

            reciprocal_rank=reciprocal_rank,

            hit_rate=hit_rate,

            ndcg=ndcg,

            f1=f1
        )