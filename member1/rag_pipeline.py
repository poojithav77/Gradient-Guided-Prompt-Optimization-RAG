import json
import os

import faiss
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

from query_decomposer import decompose_question


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

INDEX_FILE = os.path.join(
    "indexes",
    "hotpot_test.index"
)

METADATA_FILE = os.path.join(
    "indexes",
    "hotpot_test_metadata.json"
)

OUTPUT_DIR = "outputs"

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "retrieval_results.jsonl"
)

NUM_QUESTIONS = 100


def load_retriever():

    print("Loading Sentence Transformer...")

    model = SentenceTransformer(
        MODEL_NAME
    )

    print("Loading FAISS index...")

    index = faiss.read_index(
        INDEX_FILE
    )

    print("Loading document metadata...")

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        documents = json.load(file)

    print("Retriever loaded successfully!")

    print(
        "Number of documents:",
        len(documents)
    )

    return model, index, documents


def retrieve_documents(
    model,
    index,
    documents,
    query,
    top_k=5
):

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    query_embedding = query_embedding.astype(
        "float32"
    )

    distances, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for distance, index_id in zip(
        distances[0],
        indices[0]
    ):

        document = documents[index_id]

        results.append({
            "title": document["title"],
            "text": document["text"],
            "distance": float(distance)
        })

    return results


def process_question(
    question,
    model,
    index,
    documents
):

    print("\n" + "-" * 70)

    print("QUESTION:")

    print(question)

    # Decompose question
    subquestions = decompose_question(
        question
    )

    retrieval_results = []

    # Retrieve for every sub-question
    for subquestion in subquestions:

        results = retrieve_documents(
            model,
            index,
            documents,
            subquestion,
            top_k=5
        )

        retrieval_results.append({
            "subquestion": subquestion,
            "retrieved_documents": results
        })

    output = {
        "question": question,
        "subquestions": subquestions,
        "retrieval": retrieval_results
    }

    return output


if __name__ == "__main__":

    print("=" * 70)
    print("MULTI-HOP RAG BATCH RETRIEVAL")
    print("=" * 70)

    # Load HotpotQA
    print("\nLoading HotpotQA...")

    dataset = load_dataset(
        "hotpotqa/hotpot_qa",
        "fullwiki"
    )

    examples = dataset[
        "train"
    ].select(
        range(NUM_QUESTIONS)
    )

    print(
        "Questions to process:",
        len(examples)
    )

    # Load retriever
    model, index, documents = (
        load_retriever()
    )

    # Create output directory
    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # Open JSONL output file
    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        for number, example in enumerate(
            examples,
            start=1
        ):

            print(
                f"\nProcessing question "
                f"{number}/{len(examples)}"
            )

            result = process_question(
                example["question"],
                model,
                index,
                documents
            )

            # Add gold answer for Member 2
            result["gold_answer"] = (
                example["answer"]
            )

            # Add supporting facts
            result["supporting_facts"] = (
                example["supporting_facts"]
            )

            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                )
                + "\n"
            )

    print("\n" + "=" * 70)

    print(
        "BATCH RETRIEVAL COMPLETED"
    )

    print(
        "Output:",
        OUTPUT_FILE
    )

    print("=" * 70)