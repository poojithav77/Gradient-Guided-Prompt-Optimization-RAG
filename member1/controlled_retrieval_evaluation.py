import json
import os

import faiss
from datasets import load_dataset
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

INDEX_FILE = os.path.join(
    "indexes",
    "hotpot_controlled.index"
)

METADATA_FILE = os.path.join(
    "indexes",
    "hotpot_controlled_metadata.json"
)


def load_retriever():

    print("Loading Sentence Transformer...")

    model = SentenceTransformer(
        MODEL_NAME
    )

    print("Loading controlled FAISS index...")

    index = faiss.read_index(
        INDEX_FILE
    )

    print("Loading metadata...")

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        documents = json.load(file)

    return model, index, documents


def get_gold_titles(example):

    supporting_facts = example[
        "supporting_facts"
    ]

    return set(
        supporting_facts["title"]
    )


def evaluate(
    model,
    index,
    documents,
    examples,
    top_k
):

    questions = [
        example["question"]
        for example in examples
    ]

    print(
        f"\nEncoding {len(questions)} questions..."
    )

    embeddings = model.encode(
        questions,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    embeddings = embeddings.astype(
        "float32"
    )

    print("\nSearching FAISS...")

    distances, indices = index.search(
        embeddings,
        top_k
    )

    total_gold = 0
    retrieved_gold = 0
    complete_questions = 0

    for i, example in enumerate(examples):

        gold_titles = get_gold_titles(
            example
        )

        retrieved_titles = set()

        for index_id in indices[i]:

            if index_id >= 0:

                retrieved_titles.add(
                    documents[index_id]["title"]
                )

        hits = gold_titles.intersection(
            retrieved_titles
        )

        total_gold += len(
            gold_titles
        )

        retrieved_gold += len(
            hits
        )

        if gold_titles.issubset(
            retrieved_titles
        ):

            complete_questions += 1

    document_recall = (
        retrieved_gold / total_gold
    )

    question_recall = (
        complete_questions
        / len(examples)
    )

    return (
        document_recall,
        question_recall
    )


if __name__ == "__main__":

    print("=" * 70)
    print("CONTROLLED FAISS RETRIEVAL EVALUATION")
    print("=" * 70)

    print("\nLoading HotpotQA...")

    dataset = load_dataset(
        "hotpotqa/hotpot_qa",
        "fullwiki"
    )

    # Use the same 1000 examples as
    # the original prototype evaluation.
    examples = dataset["train"].select(
        range(1000)
    )

    model, index, documents = (
        load_retriever()
    )

    print(
        "\nEvaluation examples:",
        len(examples)
    )

    print(
        "Indexed documents:",
        len(documents)
    )

    for k in [1, 3, 5]:

        print("\n" + "-" * 70)

        print(
            f"Evaluating Recall@{k}"
        )

        print("-" * 70)

        document_recall, question_recall = (
            evaluate(
                model,
                index,
                documents,
                examples,
                k
            )
        )

        print(
            f"\nDocument Recall@{k}: "
            f"{document_recall * 100:.2f}%"
        )

        print(
            f"Question Recall@{k}: "
            f"{question_recall * 100:.2f}%"
        )

    print("\n" + "=" * 70)
    print("CONTROLLED RETRIEVAL EVALUATION COMPLETED")
    print("=" * 70)