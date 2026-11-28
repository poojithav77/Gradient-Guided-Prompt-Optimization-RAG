import json
import os

import faiss
from datasets import load_dataset
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

INDEX_FILE = os.path.join(
    "indexes",
    "hotpot_test.index"
)

METADATA_FILE = os.path.join(
    "indexes",
    "hotpot_test_metadata.json"
)


def load_retriever():

    print("Loading Sentence Transformer...")

    model = SentenceTransformer(
        MODEL_NAME
    )

    print("Loading FAISS index...")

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

    gold_titles = set(
        supporting_facts["title"]
    )

    return gold_titles


def evaluate_retrieval(
    model,
    index,
    documents,
    examples,
    top_k=5
):

    questions = [
        example["question"]
        for example in examples
    ]

    print(
        f"\nEncoding {len(questions)} questions..."
    )

    query_embeddings = model.encode(
        questions,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    query_embeddings = query_embeddings.astype(
        "float32"
    )

    print("\nSearching FAISS...")

    distances, indices = index.search(
        query_embeddings,
        top_k
    )

    total_gold_documents = 0
    retrieved_gold_documents = 0

    questions_with_all_gold_retrieved = 0

    for i, example in enumerate(examples):

        gold_titles = get_gold_titles(
            example
        )

        retrieved_titles = set()

        for index_id in indices[i]:

            if index_id < 0:
                continue

            retrieved_titles.add(
                documents[index_id]["title"]
            )

        hits = gold_titles.intersection(
            retrieved_titles
        )

        total_gold_documents += len(
            gold_titles
        )

        retrieved_gold_documents += len(
            hits
        )

        if gold_titles.issubset(
            retrieved_titles
        ):
            questions_with_all_gold_retrieved += 1

    document_recall = (
        retrieved_gold_documents
        / total_gold_documents
    )

    question_recall = (
        questions_with_all_gold_retrieved
        / len(examples)
    )

    return document_recall, question_recall


if __name__ == "__main__":

    print("=" * 70)
    print("HOTPOTQA RETRIEVAL EVALUATION")
    print("=" * 70)

    # Load the same HotpotQA training data
    # used to build our prototype index.
    print("\nLoading HotpotQA...")

    dataset = load_dataset(
        "hotpotqa/hotpot_qa",
        "fullwiki"
    )

    # Our current FAISS index was built
    # from the first 1000 training examples.
    examples = dataset["train"].select(
        range(1000)
    )

    model, index, documents = load_retriever()

    print(
        "\nNumber of evaluation examples:",
        len(examples)
    )

    print(
        "Number of indexed documents:",
        len(documents)
    )

    for k in [1, 3, 5]:

        print("\n" + "-" * 70)
        print(f"Evaluating Recall@{k}")
        print("-" * 70)

        document_recall, question_recall = (
            evaluate_retrieval(
                model,
                index,
                documents,
                examples,
                top_k=k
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
    print("RETRIEVAL EVALUATION COMPLETED")
    print("=" * 70)