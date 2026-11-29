import json
import os
import time
from pathlib import Path
from google import genai

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "generated_answers.jsonl"
OUTPUT_FILE = BASE_DIR / "judge_results.jsonl"
MODEL = "gemini-3.5-flash-lite"

JUDGE_PROMPT = """
You are a careful evaluator of a multi-hop retrieval-augmented
question-answering system.

Evaluate the answer using the question, retrieved evidence,
sub-questions, and reference answer supplied below.

Score each metric from 0.0 to 1.0:
- answer_relevance: Does the answer address the question?
- context_relevance: How useful is the retrieved evidence?
- groundedness: Are the answer's claims supported by that evidence?
- accuracy: Does the answer match the reference answer in meaning?

Diagnose these faults independently:
- retrieval_fault: Necessary evidence is missing, inadequate,
  or not retrieved.
- reasoning_fault: The evidence is available, but the answer
  draws an incorrect conclusion or combines evidence incorrectly.
- hallucination_fault: The answer asserts unsupported information.
- no_fault: No significant retrieval, reasoning, or hallucination
  fault is identified.

A case may contain more than one fault. Set no_fault to true only
when none of the other three faults is present.

Do not assume that an incorrect answer automatically means
retrieval failed. Inspect the context first.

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

Use numeric scores between 0 and 1 and Boolean values for faults.
Do not include Markdown fences.
"""

def parse_json(text):
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("Judge response did not contain a JSON object.")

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
        result[key] = float(value)

    for key in faults:
        if not isinstance(result.get(key), bool):
            raise ValueError(f"{key} must be Boolean.")

    if result["no_fault"] and any(
        result[key] for key in faults if key != "no_fault"
    ):
        raise ValueError("no_fault cannot coexist with another fault.")

    if not isinstance(result.get("diagnosis"), str):
        raise ValueError("diagnosis must be a string.")
    if not isinstance(result.get("explanation"), str):
        raise ValueError("explanation must be a string.")

    return result

def main():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing.")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing input: {INPUT_FILE}")

    client = genai.Client(api_key=api_key)
    limit = int(os.getenv("RAG_LIMIT", "3"))
    processed = 0

    with INPUT_FILE.open("r", encoding="utf-8-sig") as source, \
         OUTPUT_FILE.open("w", encoding="utf-8") as output:

        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue

            record = json.loads(line)

            payload = {
                "question": record.get("question", ""),
                "subquestions": record.get("subquestions", []),
                "generated_answer": record.get("generated_answer", ""),
                "retrieved_context": record.get("retrieved_context", ""),
                "gold_answer": record.get("gold_answer")
            }

            if not payload["question"] or not payload["generated_answer"]:
                print(f"Skipping record {line_number}: missing question or answer.")
                continue

            prompt = JUDGE_PROMPT + "\n\nCase to evaluate:\n" + json.dumps(
                payload, ensure_ascii=False
            )

            try:
                response = client.models.generate_content(
                    model=MODEL,
                    contents=prompt
                )

                if not response.text:
                    raise ValueError("Gemini returned an empty judge response.")

                result = validate_result(parse_json(response.text))

                result_record = {
                    "question": payload["question"],
                    "gold_answer": payload["gold_answer"],
                    "generated_answer": payload["generated_answer"],
                    "judge": result
                }

                output.write(json.dumps(result_record, ensure_ascii=False) + "\n")
                output.flush()

                processed += 1
                print(f"\nRecord {processed}: {payload['question']}")
                print(json.dumps(result, indent=2, ensure_ascii=False))

            except Exception as error:
                print(
                    f"Error on record {line_number}: "
                    f"{type(error).__name__}: {error}"
                )

            if processed >= limit:
                break

            time.sleep(1)

    print(f"\nJudge completed. Successful evaluations: {processed}")
    print(f"Output file: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
