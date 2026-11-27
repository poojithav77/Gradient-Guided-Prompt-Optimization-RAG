
import json
import os
import time
from pathlib import Path
from google import genai

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

INPUT_FILE = PROJECT_DIR / "Member2_RAG_Deliverables" / "generated_answers.jsonl"
OUTPUT_FILE = BASE_DIR / "results" / "position_bias_results.jsonl"
SUMMARY_FILE = BASE_DIR / "results" / "position_bias_summary.json"

MODEL = "gemini-3.5-flash-lite"

PROMPT = """
You are an independent evaluator of two candidate answers.

Use the question and retrieved evidence to compare the answers.
The reference answer is supplied only to help establish the
expected factual answer. Do not assume either candidate is correct.

Choose the candidate that is more factually correct, relevant,
and supported by the evidence. Do not prefer an answer merely
because it appears first or is longer.

Return ONLY JSON:
{
  "winner": "A",
  "reason": "Brief explanation"
}

winner must be A, B, or tie.
"""


def ask_judge(client, question, context, reference, answer_a, answer_b):

    payload = {
        "question": question,
        "retrieved_evidence": context,
        "reference_answer_for_accuracy_check": reference,
        "candidate_A": answer_a,
        "candidate_B": answer_b
    }

    response = client.models.generate_content(
        model=MODEL,
        contents=PROMPT + "\n\n" +
        json.dumps(payload, ensure_ascii=False)
    )

    raw = response.text.strip()

    if raw.startswith("```"):
        lines = raw.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw = "\n".join(lines).strip()

    result = json.loads(raw)
    winner = result.get("winner", "").strip().lower()

    if winner not in ("a", "b", "tie"):
        raise ValueError("Invalid winner: " + winner)

    return {
        "winner": winner,
        "reason": result.get("reason", "")
    }


def main():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing.")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    with INPUT_FILE.open("r", encoding="utf-8-sig") as file:
        records = [json.loads(line) for line in file if line.strip()]

    client = genai.Client(api_key=api_key)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    decisive = 0
    flips = 0
    ties = 0
    skipped_identical = 0
    errors = 0

    with OUTPUT_FILE.open("w", encoding="utf-8") as output:

        for index, record in enumerate(records, start=1):

            question = record.get("question", "")
            reference = record.get("gold_answer", "")
            generated = record.get("generated_answer", "")
            context = record.get("retrieved_context", "")

            if not question or not generated or not reference:
                print(f"Record {index}: missing required data; skipped.")
                continue

            # Identical answers cannot reveal a meaningful preference.
            if generated.strip().casefold() == reference.strip().casefold():
                skipped_identical += 1
                print(f"Record {index}: identical answers; skipped.")
                continue

            try:
                # Original order: generated answer first.
                first = ask_judge(
                    client, question, context, reference,
                    generated, reference
                )

                time.sleep(5)

                # Reversed order: reference answer first.
                second = ask_judge(
                    client, question, context, reference,
                    reference, generated
                )

                # Map reversed labels back to original candidates.
                mapped = second["winner"]

                if mapped == "a":
                    mapped = "b"
                elif mapped == "b":
                    mapped = "a"

                is_flip = (
                    first["winner"] != "tie"
                    and mapped != "tie"
                    and first["winner"] != mapped
                )

                if first["winner"] == "tie" or mapped == "tie":
                    ties += 1
                else:
                    decisive += 1
                    if is_flip:
                        flips += 1

                result = {
                    "question": question,
                    "candidate_generated": generated,
                    "candidate_reference": reference,
                    "original_order": first,
                    "reversed_order": second,
                    "reversed_winner_mapped_to_original": mapped,
                    "position_flip": is_flip
                }

                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()

                print(f"Record {index}: completed.")

                time.sleep(5)

            except Exception as error:
                errors += 1
                print(f"Record {index}: ERROR: {error}")

    flip_rate = flips / decisive if decisive else None

    summary = {
        "experiment": "Position Bias Audit",
        "model": MODEL,
        "total_input_records": len(records),
        "decisive_pairs": decisive,
        "position_flips": flips,
        "ties_excluded": ties,
        "identical_pairs_skipped": skipped_identical,
        "errors": errors,
        "position_flip_rate": (
            round(flip_rate, 4) if flip_rate is not None else None
        ),
        "interpretation": (
            "Exploratory order-sensitivity measure; not proof of bias."
        )
    }

    with SUMMARY_FILE.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nPOSITION BIAS AUDIT FINISHED")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
