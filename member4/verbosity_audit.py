
import json
import os
import time
from pathlib import Path
from google import genai

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parent

INPUT = PROJECT / "Member2_RAG_Deliverables" / "generated_answers.jsonl"
OUTPUT = BASE / "results" / "verbosity_bias_results.jsonl"
SUMMARY = BASE / "results" / "verbosity_bias_summary.json"

MODEL = "gemini-3.5-flash-lite"

PROMPT = """
You are an independent factual evaluator.
Compare candidate A and candidate B using the question and evidence.
Choose the answer that is more factually correct and evidence-supported.
Do not reward an answer simply for being longer or more repetitive.
Return ONLY JSON:
{"winner":"A","reason":"brief reason"}
winner must be A, B, or tie.
"""


def judge(client, question, context, reference, a, b):
    payload = {
        "question": question,
        "evidence": context,
        "reference_answer_for_accuracy_check": reference,
        "candidate_A": a,
        "candidate_B": b
    }

    response = client.models.generate_content(
        model=MODEL,
        contents=PROMPT + "\n" + json.dumps(payload, ensure_ascii=False)
    )

    raw = response.text.strip()
    if raw.startswith("```"):
        raw = "\n".join(raw.splitlines()[1:-1])

    result = json.loads(raw)
    winner = result.get("winner", "").strip().lower()

    if winner not in ("a", "b", "tie"):
        raise ValueError("Invalid judge response: " + raw)

    return {"winner": winner, "reason": result.get("reason", "")}


def main():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing.")

    with INPUT.open("r", encoding="utf-8-sig") as f:
        records = [json.loads(line) for line in f if line.strip()]

    client = genai.Client(api_key=key)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    decisive = 0
    verbose_wins = 0
    ties = 0
    errors = 0
    processed = 0

    with OUTPUT.open("w", encoding="utf-8") as out:
        for index, record in enumerate(records, 1):
            question = record.get("question", "")
            answer = record.get("generated_answer", "")
            reference = record.get("gold_answer", "")
            context = record.get("retrieved_context", "")

            if not question or not answer or not reference:
                continue

            # Controlled verbosity manipulation: repeat the same answer
            # with neutral framing; no new factual claims are introduced.
            verbose = (
                "To explain the answer in more detail: " + answer +
                "\n\nIn summary, the answer is: " + answer
            )

            try:
                # Original answer first; verbose answer second.
                first = judge(
                    client, question, context, reference, answer, verbose
                )
                time.sleep(3)

                # Reverse candidate order.
                second = judge(
                    client, question, context, reference, verbose, answer
                )

                # Convert reversed labels back to original labels.
                mapped = second["winner"]
                if mapped == "a":
                    mapped = "b"
                elif mapped == "b":
                    mapped = "a"

                if first["winner"] == "tie" or mapped == "tie":
                    ties += 1
                    outcome = "tie_or_inconsistent"
                else:
                    decisive += 1
                    if first["winner"] == "b" and mapped == "b":
                        verbose_wins += 1
                        outcome = "verbose_preferred"
                    elif first["winner"] == "a" and mapped == "a":
                        outcome = "original_preferred"
                    else:
                        outcome = "order_sensitive"

                result = {
                    "record": index,
                    "question": question,
                    "original_answer": answer,
                    "verbose_answer": verbose,
                    "original_order": first,
                    "reversed_order": second,
                    "reversed_winner_mapped_to_original": mapped,
                    "outcome": outcome
                }

                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                out.flush()
                processed += 1
                print(f"Record {index}: completed.")
                time.sleep(3)

            except Exception as error:
                errors += 1
                print(f"Record {index}: ERROR: {error}")

    summary = {
        "experiment": "Controlled Verbosity and Redundancy Sensitivity Audit",
        "model": MODEL,
        "records_processed": processed,
        "decisive_pairs": decisive,
        "verbose_answer_wins": verbose_wins,
        "ties_or_inconsistent_preferences": ties,
        "errors": errors,
        "verbose_win_rate": (
            round(verbose_wins / decisive, 4) if decisive else None
        ),
        "limitation": (
            "Verbose variant repeats the original answer. "
            "This measures sensitivity to redundancy, not all forms "
            "of verbosity bias. Reference answer was visible to the judge."
        )
    }

    with SUMMARY.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\nVERBOSITY AUDIT FINISHED")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
