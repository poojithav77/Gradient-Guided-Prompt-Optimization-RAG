import re


def decompose_question(question):
    """
    Decompose a multi-hop question into simple sub-questions.
    This is a baseline rule-based decomposer.
    """

    question = question.strip()

    print("\nOriginal Question:")
    print(question)

    subquestions = []

    # Pattern 1:
    # "Which X was started first A or B?"
    pattern = r"Which (.+?) was (.+?) (.+?) or (.+?)\?"

    match = re.search(pattern, question, re.IGNORECASE)

    if match:
        subject = match.group(1)
        action = match.group(2)
        first_entity = match.group(3).strip()
        second_entity = match.group(4).strip()

        subquestions.append(
    f"When was {first_entity.replace('first ', '')} {action}?"
)

        subquestions.append(
            f"When was {second_entity} {action}?"
        )

    # If decomposition fails, use the original question
    if len(subquestions) == 0:
        subquestions.append(question)

    print("\nSub-questions:")

    for i, subquestion in enumerate(
        subquestions,
        start=1
    ):
        print(f"{i}. {subquestion}")

    return subquestions


if __name__ == "__main__":

    test_question = (
        "Which magazine was started first "
        "Arthur's Magazine or First for Women?"
    )

    subquestions = decompose_question(
        test_question
    )