
import json
import os
import time
from pathlib import Path
from google import genai

ROOT = Path(__file__).resolve().parent.parent
M2 = ROOT / "Member2_RAG_Deliverables"
M3 = ROOT / "member3_starter" / "results"
OUT = ROOT / "member4" / "results"

MODEL = "gemini-3.5-flash-lite"

def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]

def load_context(record):
    sections = []
    for item in record.get("retrieval", []):
        sections.append("Sub-question: " + item.get("subquestion", ""))
        for doc in item.get("retrieved_documents", []):
            sections.append(
                "Document title: " + doc.get("title", "Untitled")
                + "\nEvidence: " + doc.get("text", "")
            )
    return "\n\n".join(sections)

def main():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing.")

    optimized = json.loads(
        (M3 / "optimized_prompts.json").read_text(encoding="utf-8")
    )

    scalar_prompt = optimized["scalar_feedback_answer_prompt"]
    fault_prompt = optimized["fault_specific_answer_prompt"]

    baseline = read_jsonl(M2 / "generated_answers.jsonl")
    logs = read_jsonl(M3 / "iteration_logs.jsonl")
    retrieval = read_jsonl(M2 / "retrieval_results.jsonl")

    used = {r.get("question", "").strip() for r in logs}
    held_questions = {
        r.get("question", "").strip()
        for r in baseline
        if r.get("question", "").strip() not in used
    }

    retrieval_by_question = {
        r["question"].strip(): r for r in retrieval
    }

    selected = [
        r for r in baseline
        if r.get("question", "").strip() in held_questions
        and r.get("question", "").strip() in retrieval_by_question
    ]

    limit = int(os.getenv("M4_LIMIT", "2"))
    selected = selected[:limit]

    client = genai.Client(api_key=api_key)

    for method, template in [
        ("scalar", scalar_prompt),
        ("fault_specific", fault_prompt)
    ]:
        output_path = OUT / f"{method}_heldout_answers.jsonl"
        completed = {}

        if output_path.exists():
            for row in read_jsonl(output_path):
                completed[row.get("question", "").strip()] = row

        with output_path.open("a", encoding="utf-8") as output:
            for baseline_row in selected:
                question = baseline_row["question"].strip()

                if question in completed:
                    print(f"{method}: already completed, skipping.")
                    continue

                record = retrieval_by_question[question]
                context = load_context(record)

                prompt = f"""
{template}

Original question:
{question}

Sub-questions:
{json.dumps(record.get("subquestions", []), ensure_ascii=False)}

Retrieved evidence:
{context}
"""

                try:
                    response = client.models.generate_content(
                        model=MODEL,
                        contents=prompt
                    )

                    answer = (response.text or "").strip()
                    if not answer:
                        raise RuntimeError("Empty Gemini response.")

                    result = {
                        "method": method,
                        "model": MODEL,
                        "question": question,
                        "gold_answer": baseline_row.get("gold_answer"),
                        "generated_answer": answer,
                        "retrieved_context": context
                    }

                    output.write(json.dumps(result, ensure_ascii=False) + "\n")
                    output.flush()

                    print(f"\n{method} completed.")
                    print("Question:", question)
                    print("Answer:", answer[:500])

                except Exception as error:
                    print(
                        f"{method} error for question: {question}\n"
                        f"{type(error).__name__}: {error}"
                    )

                time.sleep(2)

        print(f"\nSaved {method} results to: {output_path}")

    print("\nTest run finished.")

if __name__ == "__main__":
    main()
