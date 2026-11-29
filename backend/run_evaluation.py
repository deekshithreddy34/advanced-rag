import json

from uuid import UUID

from pathlib import Path

from app.db.session import SessionLocal

from app.evaluation.dataset import (
    EvaluationDataset
)

from app.evaluation.runner import (
    EvaluationRunner
)

from app.schemas.evaluation import (
    EvaluationRequest
)


knowledge_base_id = UUID(
    input("Enter knowledge base ID: ").strip()
)


dataset = EvaluationDataset.load(
    "evaluation_datasets/sample_pdf.json"
)


request = EvaluationRequest(
    dataset=dataset,

    strategies=[
        "semantic",
        "bm25",
        "hybrid",
        "cross_encoder"
    ],

    k=3,

    retrieval_limit=20
)


with SessionLocal() as db:

    report = EvaluationRunner.run(
        db=db,

        knowledge_base_id=knowledge_base_id,

        data=request
    )


print("\n" + "=" * 80)

print("Dataset:", report.dataset_name)

print("Questions:", report.total_questions)

print("Top K:", report.k)

print("Total latency:", report.total_latency_ms)

print("=" * 80)


for summary in report.summaries:

    print("\nStrategy:", summary.strategy)

    print("Precision:", summary.precision_at_k)

    print("Recall:", summary.recall_at_k)

    print("MRR:", summary.mrr_at_k)

    print("Hit Rate:", summary.hit_rate_at_k)

    print("nDCG:", summary.ndcg_at_k)

    print("F1:", summary.mean_f1_at_k)

    print(
        "Average latency:",
        summary.average_latency_ms
    )

    print("P95 latency:", summary.p95_latency_ms)

    print(
        "Successful questions:",
        summary.successful_questions
    )

    print(
        "Failed questions:",
        summary.failed_questions
    )


output_directory = Path(
    "evaluation_reports"
)

output_directory.mkdir(
    exist_ok=True
)


output_path = (
    output_directory
    / "retrieval_benchmark.json"
)


with output_path.open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report.model_dump(mode="json"),

        file,

        indent=4,

        ensure_ascii=False
    )


print("\nEvaluation report saved to:")

print(output_path)