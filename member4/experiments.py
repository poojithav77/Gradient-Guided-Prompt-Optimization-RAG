
import json
import csv
from pathlib import Path

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parent

BASELINE_FILE = (
    PROJECT / "Member2_RAG_Deliverables" / "evaluation_summary.json"
)
LOG_FILE = (
    PROJECT / "member3_starter" / "results" / "iteration_logs.jsonl"
)
OPTIMIZER_FILE = (
    PROJECT / "member3_starter" / "results" / "optimized_prompts.json"
)

RESULTS = BASE / "results"
CSV_FILE = RESULTS / "experiment_comparison.csv"
JSON_FILE = RESULTS / "experiment_comparison_summary.json"


def main():
    with BASELINE_FILE.open(encoding="utf-8-sig") as f:
        baseline = json.load(f)

    with LOG_FILE.open(encoding="utf-8-sig") as f:
        logs = [json.loads(line) for line in f if line.strip()]

    with OPTIMIZER_FILE.open(encoding="utf-8-sig") as f:
        optimizer = json.load(f)

    experiments = {}

    for name in ("scalar_feedback", "fault_specific"):
        selected = [
            record for record in logs
            if record.get("experiment") == name
        ]

        scores = [
            record["overall_score"]
            for record in selected
            if isinstance(record.get("overall_score"), (int, float))
        ]

        experiments[name] = {
            "log_entries": len(selected),
            "prompt_changes": sum(
                record.get("prompt_changed") is True
                for record in selected
            ),
            "average_optimizer_score": (
                round(sum(scores) / len(scores), 4)
                if scores else None
            )
        }

    judge_scores = baseline.get("average_judge_scores", {})
    fault_counts = baseline.get("fault_counts", {})

    rows = [
        {
            "method": "Baseline RAG",
            "exact_match": baseline.get("exact_match"),
            "token_f1": baseline.get("token_f1"),
            "answer_relevance": judge_scores.get("answer_relevance"),
            "context_relevance": judge_scores.get("context_relevance"),
            "groundedness": judge_scores.get("groundedness"),
            "accuracy": judge_scores.get("accuracy"),
            "prompt_changes": "Not applicable",
            "post_optimization_evaluation": "Baseline evaluated"
        },
        {
            "method": "Scalar TextGrad",
            "exact_match": "Not available",
            "token_f1": "Not available",
            "answer_relevance": "Not available",
            "context_relevance": "Not available",
            "groundedness": "Not available",
            "accuracy": "Not available",
            "prompt_changes": experiments["scalar_feedback"]["prompt_changes"],
            "post_optimization_evaluation": "Not performed"
        },
        {
            "method": "Fault-specific TextGrad",
            "exact_match": "Not available",
            "token_f1": "Not available",
            "answer_relevance": "Not available",
            "context_relevance": "Not available",
            "groundedness": "Not available",
            "accuracy": "Not available",
            "prompt_changes": experiments["fault_specific"]["prompt_changes"],
            "post_optimization_evaluation": "Not performed"
        }
    ]

    RESULTS.mkdir(parents=True, exist_ok=True)

    with CSV_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "experiment": "Baseline vs TextGrad Optimization Comparison",
        "baseline_metrics": {
            "exact_match": baseline.get("exact_match"),
            "token_f1": baseline.get("token_f1"),
            "average_judge_scores": judge_scores,
            "fault_counts": fault_counts
        },
        "optimizer_statistics": experiments,
        "optimizer_records_processed": optimizer.get(
            "records_processed"
        ),
        "comparison_rows": rows,
        "conclusion": (
            "Baseline quality metrics are available. Scalar and "
            "fault-specific prompt optimization statistics are available, "
            "but post-optimization RAG quality metrics are missing. "
            "Therefore, no performance winner can be established."
        ),
        "limitation": (
            "A fair three-way comparison requires running both optimized "
            "prompt configurations on the same held-out questions and "
            "evaluating their generated answers."
        )
    }

    with JSON_FILE.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    print("\nEXPERIMENT COMPARISON FINISHED")
    print(json.dumps(report, indent=4, ensure_ascii=False))
    print("\nCSV saved:", CSV_FILE)
    print("JSON saved:", JSON_FILE)


if __name__ == "__main__":
    main()
