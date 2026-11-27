
import json
from pathlib import Path
from collections import defaultdict

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parent

LOG_FILE = PROJECT / "member3_starter" / "results" / "iteration_logs.jsonl"
PROMPT_FILE = PROJECT / "member3_starter" / "results" / "optimized_prompts.json"
OUTPUT = BASE / "results" / "bias_propagation_summary.json"


def main():
    with LOG_FILE.open("r", encoding="utf-8-sig") as file:
        logs = [json.loads(line) for line in file if line.strip()]

    with PROMPT_FILE.open("r", encoding="utf-8-sig") as file:
        prompts = json.load(file)

    groups = defaultdict(list)

    for record in logs:
        experiment = record.get("experiment", "unknown")
        groups[experiment].append(record)

    experiment_report = {}

    for experiment, records in groups.items():
        scores = [
            r["overall_score"]
            for r in records
            if isinstance(r.get("overall_score"), (int, float))
        ]

        changed = sum(
            1 for r in records if r.get("prompt_changed") is True
        )

        length_changes = [
            len(r.get("updated_prompt", "")) -
            len(r.get("previous_prompt", ""))
            for r in records
            if r.get("prompt_changed") is True
        ]

        experiment_report[experiment] = {
            "records": len(records),
            "prompt_changes": changed,
            "unchanged_prompts": len(records) - changed,
            "average_recorded_score": (
                round(sum(scores) / len(scores), 4) if scores else None
            ),
            "average_prompt_length_change_characters": (
                round(sum(length_changes) / len(length_changes), 2)
                if length_changes else None
            ),
            "iterations": sorted(set(
                r.get("iteration") for r in records
                if r.get("iteration") is not None
            ))
        }

    report = {
        "analysis": "Judge Feedback and TextGrad Bias Propagation",
        "total_iteration_log_records": len(logs),
        "experiment_breakdown": experiment_report,
        "optimizer_records_read": prompts.get("records_read"),
        "optimizer_records_processed": prompts.get("records_processed"),
        "textgrad_model": prompts.get("textgrad_model"),
        "optimized_prompt_fields": [
            key for key in prompts if "prompt" in key.lower()
        ],
        "optimized_prompts_available": True,
        "post_optimization_rag_evaluation_available": False,
        "findings": [
            "The iteration logs distinguish scalar_feedback and fault_specific experiments.",
            "Prompt changes are recorded through previous_prompt, updated_prompt and prompt_changed.",
            "Recorded overall scores describe the optimizer's logged feedback and are not independent post-optimization RAG accuracy measurements.",
            "Prompt modifications demonstrate an optimization pathway through which judge feedback can influence later instructions.",
            "The available data does not establish that judge bias caused a specific prompt change or downstream answer error."
        ],
        "conclusion": (
            "The logs provide evidence of prompt modification under "
            "scalar and fault-specific feedback. Actual downstream bias "
            "propagation and its effect on RAG answer quality remain "
            "unverified because optimized prompts have not been evaluated "
            "in separate RAG runs."
        ),
        "limitations": [
            "Only the available 14 optimization log entries were analyzed.",
            "The optimizer summary reports two records processed.",
            "No separate post-optimization RAG evaluation is available.",
            "Causal bias propagation cannot be established from prompt changes alone."
        ]
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\nCORRECTED BIAS PROPAGATION ANALYSIS FINISHED")
    print(json.dumps(report, indent=4, ensure_ascii=False))
    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()
