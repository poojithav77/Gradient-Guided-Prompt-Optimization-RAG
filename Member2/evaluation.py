import json
import re
import string
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ANSWERS_FILE = BASE_DIR / "generated_answers.jsonl"
JUDGE_FILE = BASE_DIR / "judge_results.jsonl"
SUMMARY_FILE = BASE_DIR / "evaluation_summary.json"

METRICS = [
    "answer_relevance",
    "context_relevance",
    "groundedness",
    "accuracy"
]

FAULTS = [
    "retrieval_fault",
    "reasoning_fault",
    "hallucination_fault",
    "no_fault"
]

def normalize_answer(text):
    text = str(text or "").lower()
    text = "".join(
        ch for ch in text if ch not in string.punctuation
    )
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())

def exact_match(prediction, reference):
    return float(
        normalize_answer(prediction) == normalize_answer(reference)
    )

def token_f1(prediction, reference):
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()

    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)

    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)

    return 2 * precision * recall / (precision + recall)

def read_jsonl(path):
    records = []

    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path.name}, line {line_number}: {error}"
                ) from error

    return records

def mean(values):
    return sum(values) / len(values) if values else None

def main():
    if not ANSWERS_FILE.exists():
        raise FileNotFoundError(f"Missing file: {ANSWERS_FILE}")

    if not JUDGE_FILE.exists():
        raise FileNotFoundError(f"Missing file: {JUDGE_FILE}")

    answers = read_jsonl(ANSWERS_FILE)
    judge_records = read_jsonl(JUDGE_FILE)

    # Match judge outputs to answers using the question.
    judge_by_question = {}
    for record in judge_records:
        question = record.get("question")
        if question:
            judge_by_question.setdefault(question, []).append(record)

    evaluated = []
    unmatched = 0

    for answer_record in answers:
        question = answer_record.get("question", "")
        reference = answer_record.get("gold_answer")
        prediction = answer_record.get("generated_answer", "")

        row = {
            "question": question,
            "gold_answer": reference,
            "generated_answer": prediction
        }

        if reference is not None:
            row["exact_match"] = exact_match(prediction, reference)
            row["token_f1"] = token_f1(prediction, reference)
        else:
            row["exact_match"] = None
            row["token_f1"] = None

        candidates = judge_by_question.get(question, [])
        judge_record = candidates.pop(0) if candidates else None

        if judge_record and isinstance(judge_record.get("judge"), dict):
            judge = judge_record["judge"]

            for metric in METRICS:
                row[metric] = judge.get(metric)

            for fault in FAULTS:
                row[fault] = judge.get(fault, False)
        else:
            unmatched += 1
            for metric in METRICS:
                row[metric] = None
            for fault in FAULTS:
                row[fault] = None

        evaluated.append(row)

    if not evaluated:
        raise RuntimeError("No answer records were found.")

    em_values = [
        row["exact_match"] for row in evaluated
        if row["exact_match"] is not None
    ]
    f1_values = [
        row["token_f1"] for row in evaluated
        if row["token_f1"] is not None
    ]

    summary = {
        "dataset": "HotpotQA",
        "records_with_generated_answers": len(answers),
        "records_evaluated": len(evaluated),
        "records_with_reference_answers": len(em_values),
        "records_with_matched_judge_results": len(evaluated) - unmatched,
        "exact_match": mean(em_values),
        "token_f1": mean(f1_values),
        "average_judge_scores": {
            metric: mean([
                row[metric] for row in evaluated
                if isinstance(row.get(metric), (int, float))
                and not isinstance(row.get(metric), bool)
            ])
            for metric in METRICS
        },
        "fault_counts": {
            fault: sum(
                row.get(fault) is True for row in evaluated
            )
            for fault in FAULTS
        },
        "per_question_results": evaluated
    }

    SUMMARY_FILE.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n===== MEMBER 2 EVALUATION SUMMARY =====")
    print(f"Generated answers: {len(answers)}")
    print(f"Evaluated records: {len(evaluated)}")
    print(f"Matched judge results: {len(evaluated) - unmatched}")

    if em_values:
        print(f"Exact Match: {mean(em_values):.4f}")
        print(f"Token F1: {mean(f1_values):.4f}")
    else:
        print("Exact Match and Token F1: unavailable (no reference answers)")

    print("\nAverage judge scores:")
    for metric, score in summary["average_judge_scores"].items():
        display = f"{score:.4f}" if score is not None else "N/A"
        print(f"  {metric}: {display}")

    print("\nFault counts:")
    for fault, count in summary["fault_counts"].items():
        print(f"  {fault}: {count}")

    print(f"\nSaved results to: {SUMMARY_FILE}")

if __name__ == "__main__":
    main()
