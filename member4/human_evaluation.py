
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Member2_RAG_Deliverables"
RESULTS = Path(__file__).resolve().parent / "results"

ANSWERS_FILE = DATA / "generated_answers.jsonl"
JUDGE_FILE = DATA / "judge_results.jsonl"
OUTPUT_FILE = RESULTS / "human_evaluation_sheet.csv"


def load_jsonl(path):
    records = []
    with path.open("r", encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))
    return records


def main():
    answers = load_jsonl(ANSWERS_FILE)
    judges = load_jsonl(JUDGE_FILE)

    judge_lookup = {
        record.get("question", "").strip(): record
        for record in judges
    }

    rows = []
    missing = 0

    for index, answer in enumerate(answers, start=1):
        question = answer.get("question", "").strip()
        judge_record = judge_lookup.get(question)

        if judge_record is None:
            missing += 1
            judge = {}
        else:
            judge = judge_record.get("judge", {})

        rows.append({
            "case_id": index,
            "question": question,
            "retrieved_context": answer.get("retrieved_context", ""),
            "reference_answer": answer.get("gold_answer", ""),
            "generated_answer": answer.get("generated_answer", ""),
            "human_accuracy_1_to_5": "",
            "human_context_support_1_to_5": "",
            "human_relevance_1_to_5": "",
            "human_overall_1_to_5": "",
            "human_notes": "",
            "llm_judge_accuracy": judge.get("accuracy", ""),
            "llm_judge_groundedness": judge.get("groundedness", ""),
            "llm_judge_answer_relevance": judge.get("answer_relevance", ""),
            "llm_judge_context_relevance": judge.get("context_relevance", "")
        })

    RESULTS.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise ValueError("No evaluation records found.")

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("Human evaluation sheet updated.")
    print("Answer records:", len(answers))
    print("Evaluation rows:", len(rows))
    print("Missing judge matches:", missing)
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
