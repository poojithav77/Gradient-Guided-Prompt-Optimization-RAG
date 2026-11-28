import faiss
import numpy as np

from datasets import load_dataset
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

NUM_EXAMPLES = 1000


def build_documents(examples):

    documents = []
    seen = set()

    for example in examples:

        context = example["context"]

        titles = context["title"]
        sentences = context["sentences"]

        for title, article_sentences in zip(
            titles,
            sentences
        ):

            text = " ".join(
                article_sentences
            ).strip()

            key = (
                title,
                text
            )

            if text and key not in seen:

                documents.append({
                    "title": title,
                    "text": text
                })

                seen.add(key)

    return documents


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

    embeddings = model.encode(
        questions,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    embeddings = embeddings.astype(
        "float32"
    )

    distances, indices = index.search(
        embeddings,
        top_k
    )

    total_gold_documents = 0
    retrieved_gold_documents = 0

    complete_questions = 0

    for i, example in enumerate(
        examples
    ):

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

        total_gold_documents += len(
            gold_titles
        )

        retrieved_gold_documents += len(
            hits
        )

        if gold_titles.issubset(
            retrieved_titles
        ):

            complete_questions += 1

    document_recall = (
        retrieved_gold_documents
        / total_gold_documents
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
    print("SPLIT-AWARE HOTPOTQA RETRIEVAL EVALUATION")
    print("=" * 70)

    print("\nLoading HotpotQA...")

    dataset = load_dataset(
        "hotpotqa/hotpot_qa",
        "fullwiki"
    )

    examples = dataset[
        "train"
    ].select(
        range(NUM_EXAMPLES)
    )

    print(
        "\nEvaluation examples:",
        len(examples)
    )

    print(
        "\nBuilding evaluation corpus..."
    )

    documents = build_documents(
        examples
    )

    print(
        "Unique evaluation documents:",
        len(documents)
    )

    print(
        "\nLoading Sentence Transformer..."
    )

    model = SentenceTransformer(
        MODEL_NAME
    )

    print(
        "\nCreating FAISS index..."
    )

    texts = [
        document["text"]
        for document in documents
    ]

    print(
        "Generating document embeddings..."
    )

    document_embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    document_embeddings = (
        document_embeddings.astype(
            "float32"
        )
    )

    dimension = (
        document_embeddings.shape[1]
    )

    index = faiss.IndexFlatL2(
        dimension
    )

    index.add(
        document_embeddings
    )

    print(
        "\nFAISS vectors:",
        index.ntotal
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
    print("SPLIT-AWARE EVALUATION COMPLETED")
    print("=" * 70)