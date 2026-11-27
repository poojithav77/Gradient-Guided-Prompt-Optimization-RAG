
import json
import re
import string
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "member4" / "results"

def read_jsonl(name):
    with (OUT / name).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]

def normalize_answer(text):
    text = str(text or "").lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())

def exact_match(prediction, reference):
    return float(normalize_answer(prediction) == normalize_answer(reference))

def token_f1(prediction, reference):
    pred = normalize_answer(prediction).split()
    ref = normalize_answer(reference).split()

    if not pred or not ref:
        return float(pred == ref)

    overlap = sum((Counter(pred) & Counter(ref)).values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)

def extract_answer(text, method):
    text = str(text or "").strip()

    if method == "scalar":
        match = re.search(r"(?im)^\s*Answer\s*:\s*(.+)$", text)
        if match:
            text = match.group(1).strip()
            text = re.sub(r"(?i)^Answer\s*:\s*", "", text).strip()

    return text

def evaluate(records, method):
    results = []

    for r in records:
        prediction = extract_answer(r.get("generated_answer", r.get("baseline_answer", "")), method)
        reference = r.get("gold_answer", "")

        results.append({
            "question": r["question"],
            "gold_answer": reference,
            "prediction": prediction,
            "exact_match": exact_match(prediction, reference),
            "token_f1": token_f1(prediction, reference)
        })

    return results

def main():
    baseline = read_jsonl("heldout_baseline.jsonl")
    scalar = read_jsonl("scalar_heldout_answers.jsonl")
    fault = read_jsonl("fault_specific_heldout_answers.jsonl")

    datasets = {
        "Baseline RAG": evaluate(baseline, "baseline"),
        "Scalar TextGrad": evaluate(scalar, "scalar"),
        "Fault-specific TextGrad": evaluate(fault, "fault_specific")
    }

    question_sets = [
        {r["question"].strip() for r in records}
        for records in [baseline, scalar, fault]
    ]

    if not (question_sets[0] == question_sets[1] == question_sets[2]):
        raise RuntimeError("Question sets do not match.")

    summary = {
        "experiment": "Held-out performance comparison",
        "questions": len(baseline),
        "methods": {}
    }

    for method, rows in datasets.items():
        summary["methods"][method] = {
            "exact_match": sum(r["exact_match"] for r in rows) / len(rows),
            "token_f1": sum(r["token_f1"] for r in rows) / len(rows)
        }

    with (OUT / "heldout_per_question_metrics.jsonl").open("w", encoding="utf-8") as f:
        for method, rows in datasets.items():
            for row in rows:
                row["method"] = method
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    (OUT / "heldout_comparison_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n===== TASK 2: HELD-OUT PERFORMANCE =====")
    print("Questions evaluated:", len(baseline))

    for method, scores in summary["methods"].items():
        print("\n" + method)
        print("Exact Match:", round(scores["exact_match"], 4))
        print("Token F1:", round(scores["token_f1"], 4))

    print("\nSaved comparison summary and per-question metrics.")
    print("Location:", OUT)

if __name__ == "__main__":
    main()
