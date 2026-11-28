import json
import os

import faiss
from datasets import load_dataset
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

INDEX_DIR = "indexes"

INDEX_FILE = os.path.join(
    INDEX_DIR,
    "hotpot_test.index"
)

METADATA_FILE = os.path.join(
    INDEX_DIR,
    "hotpot_test_metadata.json"
)


def load_data():

    print("Loading HotpotQA...")

    dataset = load_dataset(
        "hotpotqa/hotpot_qa",
        "fullwiki"
    )

    return dataset["train"]


def extract_documents(dataset, num_examples=1000):

    print(
        f"\nProcessing first {num_examples} examples..."
    )

    documents = []

    seen = set()

    for example in dataset.select(
        range(num_examples)
    ):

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

    print(
        "Unique documents:",
        len(documents)
    )

    return documents


def create_embeddings(documents):

    print(
        "\nLoading Sentence Transformer..."
    )

    model = SentenceTransformer(
        MODEL_NAME
    )

    texts = [
        document["text"]
        for document in documents
    ]

    print(
        "\nGenerating embeddings..."
    )

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    embeddings = embeddings.astype(
        "float32"
    )

    print(
        "Embedding shape:",
        embeddings.shape
    )

    return model, embeddings


def build_faiss_index(
    embeddings,
    documents
):

    os.makedirs(
        INDEX_DIR,
        exist_ok=True
    )

    dimension = embeddings.shape[1]

    print(
        "\nCreating FAISS index..."
    )

    index = faiss.IndexFlatL2(
        dimension
    )

    index.add(embeddings)

    faiss.write_index(
        index,
        INDEX_FILE
    )

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            documents,
            file,
            ensure_ascii=False,
            indent=2
        )

    print(
        "\nFAISS index created!"
    )

    print(
        "Number of vectors:",
        index.ntotal
    )

    print(
        "Vector dimension:",
        dimension
    )


def search(
    model,
    index,
    documents,
    query,
    top_k=5
):

    print(
        "\nQuery:",
        query
    )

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

    print(
        "\nTop retrieved documents:"
    )

    for rank, (distance, idx) in enumerate(
        zip(
            distances[0],
            indices[0]
        ),
        start=1
    ):

        document = documents[idx]

        print(
            f"\n--- Result {rank} ---"
        )

        print(
            "Title:",
            document["title"]
        )

        print(
            "Distance:",
            distance
        )

        print(
            "Text:",
            document["text"][:500]
        )


if __name__ == "__main__":

    dataset = load_data()

    documents = extract_documents(
        dataset,
        num_examples=1000
    )

    model, embeddings = create_embeddings(
        documents
    )

    build_faiss_index(
        embeddings,
        documents
    )

    index = faiss.read_index(
        INDEX_FILE
    )

    test_query = (
        "Which magazine was started first "
        "Arthur's Magazine or First for Women?"
    )

    search(
        model,
        index,
        documents,
        test_query,
        top_k=5
    )