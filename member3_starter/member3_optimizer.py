"""Member 3: scalar-feedback and fault-specific TextGrad prompt optimization.

Input:
    judge_results.jsonl (copied from Member 2 into this same folder)

Output:
    results/optimized_prompts.json
    results/iteration_logs.jsonl

This script optimizes prompt text only. Afterward, integrate the optimized
prompts into the RAG pipeline and rerun generation, judging, and evaluation.
"""

import json
import os
from pathlib import Path

import textgrad as tg
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR.parent / "Member2_RAG_Deliverables" / "judge_results.jsonl"
RESULTS_DIR = BASE_DIR / "results"
PROMPTS_FILE = RESULTS_DIR / "optimized_prompts.json"
LOG_FILE = RESULTS_DIR / "iteration_logs.jsonl"

INITIAL_QUERY_PROMPT = """You are a question decomposition assistant for multi-hop RAG.
Break the original question into the smallest set of clear, independent subquestions
needed to answer it. Preserve names, relationships, dates and comparison targets.
Each subquestion must retrieve one useful piece of evidence. Do not answer the
question. Return only a JSON list of subquestions."""

INITIAL_ANSWER_PROMPT = """You are an evidence-grounded question-answering system.
Answer the original question using only the retrieved evidence. Combine evidence
from all relevant subquestions when needed. Check that each part of the answer is
supported by the context. Do not invent facts or add unsupported details. If the
evidence is insufficient, say so clearly. Return only a concise answer."""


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


def get_scalar_score(judge):
    """Average Member 2's four numeric judge scores."""
    keys = [
        "answer_relevance",
        "context_relevance",
        "groundedness",
        "accuracy",
    ]
    values = [judge.get(key) for key in keys]

    if not all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in values
    ):
        return None

    return sum(values) / len(values)


def optimize_once(variable, optimizer, instruction):
    """Perform one TextGrad textual-feedback optimization step."""
    optimizer.zero_grad()
    loss_fn = tg.TextLoss(instruction)
    loss = loss_fn(variable)
    loss.backward()
    optimizer.step()
    # TextGrad Variable exposes get_value() in the version used by this project.
    return variable.get_value()


def log_event(event):
    with LOG_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(event, ensure_ascii=False) + "\n")


def main():
    load_dotenv(BASE_DIR / ".env", override=True)

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is missing. Add it to the .env file "
            "in the same folder as member3_optimizer.py."
        )

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"{INPUT_FILE} not found. Copy Member 2's judge_results.jsonl "
            "into the same folder as this script."
        )

    # LiteLLM uses these variables to connect to OpenRouter.
    os.environ["OPENROUTER_API_KEY"] = api_key
    os.environ.setdefault(
        "OPENROUTER_API_BASE",
        "https://openrouter.ai/api/v1"
    )

    model_name = os.getenv(
        "TEXTGRAD_MODEL",
        "experimental:openrouter/nvidia/nemotron-3-ultra-550b-a55b:free"
    )
    max_records = int(os.getenv("RAG_LIMIT", "2"))

    # TextGrad's experimental LiteLLM engine supports OpenRouter models.
    backward_engine = tg.get_engine(model_name, cache=False)
    tg.set_backward_engine(backward_engine, override=True)

    records = read_jsonl(INPUT_FILE)[:max_records]
    if not records:
        raise RuntimeError("No judge records were found in judge_results.jsonl.")

    # Experiment A: scalar-feedback optimization of the answer prompt.
    scalar_answer = tg.Variable(
        INITIAL_ANSWER_PROMPT,
        requires_grad=True,
        role_description="answer-generation prompt for a multi-hop RAG system",
    )
    scalar_optimizer = tg.TGD(parameters=[scalar_answer])

    # Experiment B: structured fault feedback routed to the relevant prompt.
    routed_query = tg.Variable(
        INITIAL_QUERY_PROMPT,
        requires_grad=True,
        role_description="query-decomposition prompt for multi-hop RAG retrieval",
    )
    routed_answer = tg.Variable(
        INITIAL_ANSWER_PROMPT,
        requires_grad=True,
        role_description="answer-generation prompt for evidence-grounded multi-hop RAG",
    )
    query_optimizer = tg.TGD(parameters=[routed_query])
    answer_optimizer = tg.TGD(parameters=[routed_answer])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if LOG_FILE.exists():
        LOG_FILE.unlink()

    processed = 0
    skipped = 0

    for index, record in enumerate(records, start=1):
        judge = record.get("judge", {})
        question = record.get("question", "")
        generated_answer = record.get("generated_answer", "")

        if not isinstance(judge, dict) or not question:
            print(f"Skipping record {index}: question or judge object is missing.")
            skipped += 1
            continue

        score = get_scalar_score(judge)
        if score is None:
            print(f"Skipping record {index}: one or more judge scores are missing.")
            skipped += 1
            continue

        # A. Scalar feedback: use one overall score, not fault labels.
        scalar_instruction = f"""You are improving an answer-generation prompt for multi-hop RAG.

Question: {question}
Generated answer: {generated_answer}
Overall judge score: {score:.3f} on a scale from 0 (poor) to 1 (excellent).

Use the overall score as the evaluation signal. Do not use fault labels,
diagnosis, or judge explanation. Give actionable textual feedback on how the
answer-generation prompt can produce more accurate, relevant, and grounded
answers. Do not answer the question itself.
"""
        old_scalar = scalar_answer.get_value()
        new_scalar = optimize_once(
            scalar_answer, scalar_optimizer, scalar_instruction
        )

        log_event({
            "experiment": "scalar_feedback",
            "iteration": index,
            "question": question,
            "overall_score": score,
            "previous_prompt": old_scalar,
            "updated_prompt": new_scalar,
            "prompt_changed": old_scalar != new_scalar,
        })

        # B. Fault-specific feedback. These fields are nested in record["judge"].
        retrieval_fault = judge.get("retrieval_fault") is True
        reasoning_fault = judge.get("reasoning_fault") is True
        hallucination_fault = judge.get("hallucination_fault") is True

        diagnosis = judge.get("diagnosis", "")
        explanation = judge.get("explanation", "")
        routed_any = False

        if retrieval_fault:
            routed_any = True
            feedback = (
                "Fault: retrieval_fault\n"
                f"Diagnosis: {diagnosis}\n"
                f"Explanation: {explanation}"
            )
            instruction = f"""Improve a query-decomposition prompt for multi-hop RAG.

Structured judge feedback:
{feedback}

Focus only on producing subquestions that help retrieve missing or relevant
evidence. Do not change answer-generation behaviour. Preserve the requirement
to return a JSON list of subquestions. Give concise, actionable prompt feedback.
"""
            old_prompt = routed_query.get_value()
            new_prompt = optimize_once(
                routed_query, query_optimizer, instruction
            )
            log_event({
                "experiment": "fault_specific",
                "iteration": index,
                "question": question,
                "fault": "retrieval_fault",
                "previous_prompt": old_prompt,
                "updated_prompt": new_prompt,
                "prompt_changed": old_prompt != new_prompt,
            })

        answer_faults = []
        if reasoning_fault:
            answer_faults.append("reasoning_fault")
        if hallucination_fault:
            answer_faults.append("hallucination_fault")

        if answer_faults:
            routed_any = True
            feedback = (
                f"Faults: {', '.join(answer_faults)}\n"
                f"Diagnosis: {diagnosis}\n"
                f"Explanation: {explanation}"
            )
            instruction = f"""Improve an evidence-grounded answer-generation prompt for multi-hop RAG.

Structured judge feedback:
{feedback}

Focus only on reasoning over retrieved evidence and avoiding unsupported
claims. Require combining evidence across subquestions when needed, checking
claims against the context, and giving a concise answer. Do not change
retrieval or query-decomposition behaviour. Give concise, actionable feedback.
"""
            old_prompt = routed_answer.get_value()
            new_prompt = optimize_once(
                routed_answer, answer_optimizer, instruction
            )
            log_event({
                "experiment": "fault_specific",
                "iteration": index,
                "question": question,
                "fault": answer_faults,
                "previous_prompt": old_prompt,
                "updated_prompt": new_prompt,
                "prompt_changed": old_prompt != new_prompt,
            })

        if not routed_any:
            log_event({
                "experiment": "fault_specific",
                "iteration": index,
                "question": question,
                "fault": "no_fault",
                "note": "No fault-specific prompt update was made.",
            })

        processed += 1
        print(
            f"Processed {index}/{len(records)} | "
            f"score={score:.3f} | "
            f"faults={answer_faults or (['retrieval_fault'] if retrieval_fault else ['none'])}"
        )

    output = {
        "records_read": len(records),
        "records_processed": processed,
        "records_skipped": skipped,
        "textgrad_model": model_name,
        "scalar_feedback_answer_prompt": scalar_answer.get_value(),
        "fault_specific_query_prompt": routed_query.get_value(),
        "fault_specific_answer_prompt": routed_answer.get_value(),
        "note": (
            "These are optimized prompts only. Integrate the query prompt with "
            "Member 1's decomposition stage. Integrate each answer prompt into "
            "a separate run of Member 2's answer generator, then rerun judging "
            "and evaluation to measure EM and Token F1."
        ),
    }

    PROMPTS_FILE.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nTextGrad prompt optimization completed.")
    print(f"Optimized prompts: {PROMPTS_FILE}")
    print(f"Iteration log: {LOG_FILE}")


if __name__ == "__main__":
    main()
