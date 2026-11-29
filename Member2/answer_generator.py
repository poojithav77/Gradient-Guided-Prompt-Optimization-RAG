import json
import os
import time
from pathlib import Path
from google import genai

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "retrieval_results.jsonl"
OUTPUT_FILE = BASE_DIR / "generated_answers.jsonl"
MODEL = "gemini-3.5-flash-lite"

def load_context(record):
    sections = []

    for item in record.get("retrieval", []):
        subquestion = item.get("subquestion", "")
        sections.append(f"Sub-question: {subquestion}")

        for doc in item.get("retrieved_documents", []):
            title = doc.get("title", "Untitled")
            text = doc.get("text", "")
            sections.append(f"Document title: {title}\nEvidence: {text}")

    return "\n\n".join(sections)

def generate_answer(client, question, subquestions, context):
    prompt = f"""
You are an evidence-grounded question-answering system.

Original question:
{question}

Sub-questions:
{json.dumps(subquestions, ensure_ascii=False)}

Retrieved evidence:
{context}

Instructions:
1. Answer the original question, using the retrieved evidence.
2. Combine evidence across sub-questions when necessary.
3. Do not invent facts or rely on unsupported assumptions.
4. If evidence is insufficient, say so clearly.
5. Return only the concise answer, without explanations or labels.
"""

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty answer.")

    return response.text.strip()

def main():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing from this PowerShell session."
        )

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    client = genai.Client(api_key=api_key)

    # Start with three records to verify the pipeline before a full run.
    limit = int(os.getenv("RAG_LIMIT", "3"))
    processed = 0

    with INPUT_FILE.open("r", encoding="utf-8") as source, \
         OUTPUT_FILE.open("w", encoding="utf-8") as output:

        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            question = record.get("question", "")
            if not question:
                print(f"Skipping record {line_number}: no question.")
                continue

            context = load_context(record)

            if not context:
                print(f"Skipping record {line_number}: no retrieved context.")
                continue

            try:
                answer = generate_answer(
                    client,
                    question,
                    record.get("subquestions", []),
                    context
                )

                result = {
                    "question": question,
                    "subquestions": record.get("subquestions", []),
                    "gold_answer": record.get("gold_answer"),
                    "generated_answer": answer,
                    "retrieved_context": context,
                    "supporting_facts": record.get("supporting_facts", {})
                }

                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()

                processed += 1
                print(f"\nRecord {processed}")
                print(f"Question: {question}")
                print(f"Generated answer: {answer}")

            except Exception as error:
                print(
                    f"Error on record {line_number}: "
                    f"{type(error).__name__}: {error}"
                )

            if processed >= limit:
                break

            time.sleep(1)

    print(f"\nFinished. Successful answers: {processed}")
    print(f"Output file: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
