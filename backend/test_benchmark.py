from types import SimpleNamespace

from app.evaluation.benchmark import BenchmarkEngine


records = [
    SimpleNamespace(
        question_id="q1",
        strategy="hybrid",
        status="completed",
        retrieval_metrics={"recall": 0.8},
        answer_metrics={"faithfulness": 1.0},
        latency_ms=1000,
        diagnostics={
            "generation_usage": {
                "total_tokens": 500
            },
            "judge_usage": {
                "total_tokens": 300
            }
        }
    ),
    SimpleNamespace(
        question_id="q2",
        strategy="hybrid",
        status="completed",
        retrieval_metrics={"recall": 0.6},
        answer_metrics={"faithfulness": 0.5},
        latency_ms=2000,
        diagnostics={}
    ),
    SimpleNamespace(
        question_id="q1",
        strategy="semantic",
        status="completed",
        retrieval_metrics={"recall": 0.5},
        answer_metrics={"faithfulness": 0.5},
        latency_ms=800,
        diagnostics={}
    ),
    SimpleNamespace(
        question_id="q2",
        strategy="semantic",
        status="failed"
    )
]


summary = BenchmarkEngine.summarize(
    records=records,
    strategies=["hybrid", "semantic"]
)


hybrid = summary["strategies"][0]
semantic = summary["strategies"][1]


assert hybrid["successful_questions"] == 2

assert hybrid["retrieval_metrics"]["recall"]["mean"] == 0.7

assert hybrid["answer_metrics"]["faithfulness"]["mean"] == 0.75

assert hybrid["average_latency_ms"] == 1500

assert hybrid["tracked_total_tokens"] == 800

assert semantic["failed_questions"] == 1

assert semantic["success_rate"] == 0.5

assert summary["common_successful_question_ids"] == ["q1"]


print("All benchmark aggregation tests passed.")