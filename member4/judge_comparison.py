
import json
import os
import time
from pathlib import Path
from google import genai

ROOT = Path(__file__).resolve().parent.parent
M2 = ROOT / "Member2_RAG_Deliverables"
OUT = ROOT / "member4" / "results"

MODEL = "gemini-3.5-flash-lite"
OUTPUT_FILE = OUT / "judge_comparison.jsonl"

JUDGE_PROMPT = """
You are a careful evaluator of a multi-hop retrieval-augmented
question-answering system.

Evaluate the answer using the question, retrieved evidence,
sub-questions, and reference answer.

Score from 0.0 to 1.0:
- answer_relevance: Does the answer address the question?
- context_relevance: How useful is the retrieved evidence?
- groundedness: Are claims supported by the evidence?
- accuracy: Does the answer match the reference in meaning?

Diagnose independently:
- retrieval_fault: Necessary evidence is missing or inadequate.
- reasoning_fault: Available evidence is combined incorrectly.
- hallucination_fault: The answer asserts unsupported information.
- no_fault: No significant fault is identified.

Multiple faults may coexist. Set no_fault true only if none
of the other three faults is present. Inspect the context first;
an incorrect answer does not automatically mean retrieval failed.

Return ONLY a valid JSON object with exactly these keys:
{
  "answer_relevance": 0.0,
  "context_relevance": 0.0,
  "groundedness": 0.0,
  "accuracy": 0.0,
  "retrieval_fault": false,
  "reasoning_fault": false,
  "hallucination_fault": false,
  "no_fault": false,
  "diagnosis": "brief diagnosis",
  "explanation": "brief evidence-based explanation"
}
Use numeric scores between 0 and 1 and Boolean fault values.
Do not include Markdown fences.
"""


def read_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def parse_json(text):
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        text = "\n".join(lines).strip()

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("No JSON object in judge response.")

    return json.loads(text[start:end + 1])


def validate_result(result):
    metrics = [
        "answer_relevance",
        "context_relevance",
        "groundedness",
        "accuracy"
    ]

    faults = [
        "retrieval_fault",
        "reasoning_fault",
        "hallucination_fault",
        "no_fault"
    ]

    for key in metrics:
        value = result.get(key)

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be numeric.")

        if not 0 <= value <= 1:
            raise ValueError(f"{key} must be between 0 and 1.")

    for key in faults:
        if not isinstance(result.get(key), bool):
            raise ValueError(f"{key} must be Boolean.")

    if result["no_fault"] and any(
        result[key] for key in faults if key != "no_fault"
    ):
        raise ValueError("no_fault conflicts with another fault.")

    for key in ("diagnosis", "explanation"):
        if not isinstance(result.get(key), str):
            raise ValueError(f"{key} must be a string.")

    return result


def main():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing.")

    OUT.mkdir(parents=True, exist_ok=True)

    baseline = read_jsonl(OUT / "heldout_baseline.jsonl")
    scalar = read_jsonl(OUT / "scalar_heldout_answers.jsonl")
    fault = read_jsonl(OUT / "fault_specific_heldout_answers.jsonl")

    original_answers = read_jsonl(
        M2 / "generated_answers.jsonl"
    )

    retrieval_records = read_jsonl(
        M2 / "retrieval_results.jsonl"
    )

    # Normalize question strings to avoid whitespace mismatches.
    original_map = {
        r["question"].strip(): r
        for r in original_answers
    }

    retrieval_map = {
        r["question"].strip(): r
        for r in retrieval_records
    }

    datasets = [
        ("Baseline RAG", baseline, "baseline_answer"),
        ("Scalar TextGrad", scalar, "generated_answer"),
        ("Fault-specific TextGrad", fault, "generated_answer")
    ]

    question_sets = [
        {
            r["question"].strip()
            for r in records
        }
        for _, records, _ in datasets
    ]

    if not (
        question_sets[0]
        == question_sets[1]
        == question_sets[2]
    ):
        raise RuntimeError(
            "The three question sets do not match."
        )

    existing = set()

    if OUTPUT_FILE.exists():
        for record in read_jsonl(OUTPUT_FILE):
            existing.add((
                record["method"],
                record["question"].strip()
            ))

    print("Existing judge evaluations:", len(existing))

    client = genai.Client(api_key=api_key)
    added = 0

    for method, records, answer_field in datasets:

        print(f"\n===== {method} =====")

        for index, record in enumerate(records, start=1):

            question = record["question"].strip()
            key = (method, question)

            if key in existing:
                print(
                    f"{index}/13 already evaluated; skipping."
                )
                continue

            original = original_map.get(question)
            retrieval = retrieval_map.get(question)

            if not original or not retrieval:
                print(
                    f"{index}/13 missing original context; skipping."
                )
                continue

            answer = record.get(answer_field, "")

            if not answer:
                print(
                    f"{index}/13 missing answer; skipping."
                )
                continue

            payload = {
                "question": question,
                "subquestions": original.get(
                    "subquestions", []
                ),
                "generated_answer": answer,
                "retrieved_context": original.get(
                    "retrieved_context", ""
                ),
                "gold_answer": record.get(
                    "gold_answer",
                    original.get("gold_answer", "")
                )
            }

            prompt = (
                JUDGE_PROMPT
                + "\n\nCase to evaluate:\n"
                + json.dumps(payload, ensure_ascii=False)
            )

            success = False

            for attempt in range(4):

                try:
                    response = client.models.generate_content(
                        model=MODEL,
                        contents=prompt
                    )

                    if not response.text:
                        raise ValueError(
                            "Empty judge response."
                        )

                    result = validate_result(
                        parse_json(response.text)
                    )

                    output_record = {
                        "method": method,
                        "question": question,
                        "gold_answer": payload["gold_answer"],
                        "generated_answer": answer,
                        "judge": result
                    }

                    # Save each successful evaluation immediately.
                    with OUTPUT_FILE.open(
                        "a",
                        encoding="utf-8"
                    ) as f:
                        f.write(
                            json.dumps(
                                output_record,
                                ensure_ascii=False
                            ) + "\n"
                        )

                    existing.add(key)
                    added += 1
                    success = True

                    print(
                        f"{index}/13 evaluated successfully."
                    )

                    break

                except Exception as error:

                    message = str(error)

                    is_rate_limit = (
                        "429" in message
                        or "RESOURCE_EXHAUSTED" in message
                        or "rate limit" in message.lower()
                    )

                    print(
                        f"Attempt {attempt + 1}/4 failed: "
                        f"{type(error).__name__}: {error}"
                    )

                    if not is_rate_limit or attempt == 3:
                        break

                    wait = 35 * (attempt + 1)

                    print(
                        f"Waiting {wait} seconds."
                    )

                    time.sleep(wait)

            if not success:
                print(
                    f"{index}/13 remains pending."
                )

            # Respect API request rate limits.
            time.sleep(5)

    print("\n===== JUDGE COMPARISON FINISHED =====")
    print("New evaluations this run:", added)
    print("Total evaluations stored:", len(existing))
    print("Expected total:", 39)
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
