import json
import os

import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


CORPUS_FILE = os.path.join(
    "data",
    "retrieval_corpus.json"
)

INDEX_DIR = "indexes"

INDEX_FILE = os.path.join(
    INDEX_DIR,
    "hotpot_controlled.index"
)

METADATA_FILE = os.path.join(
    INDEX_DIR,
    "hotpot_controlled_metadata.json"
)

MODEL_NAME = (
    "sentence-transformers/"
    "all-MiniLM-L6-v2"
)

# Controlled corpus size
MAX_DOCUMENTS = 20000

BATCH_SIZE = 256


def load_corpus():

    print("Loading retrieval corpus...")

    with open(
        CORPUS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        documents = json.load(file)

    print(
        "Total available documents:",
        len(documents)
    )

    # Use a controlled subset so the index
    # can be built on a normal laptop.
    documents = documents[:MAX_DOCUMENTS]

    print(
        "Documents selected:",
        len(documents)
    )

    return documents


def create_index(documents):

    print("\nLoading Sentence Transformer...")

    model = SentenceTransformer(
        MODEL_NAME
    )

    dimension = 384

    index = faiss.IndexFlatL2(
        dimension
    )

    os.makedirs(
        INDEX_DIR,
        exist_ok=True
    )

    print("\nGenerating embeddings...")

    for start in tqdm(
        range(
            0,
            len(documents),
            BATCH_SIZE
        )
    ):

        end = min(
            start + BATCH_SIZE,
            len(documents)
        )

        batch_documents = documents[
            start:end
        ]

        texts = [
            document["text"]
            for document in batch_documents
        ]

        embeddings = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True
        )

        embeddings = embeddings.astype(
            "float32"
        )

        index.add(
            embeddings
        )

    print("\nFAISS index created!")

    print(
        "Total vectors:",
        index.ntotal
    )

    print(
        "Vector dimension:",
        index.d
    )

    print("\nSaving FAISS index...")

    faiss.write_index(
        index,
        INDEX_FILE
    )

    print(
        "Index saved:",
        INDEX_FILE
    )

    print("\nSaving metadata...")

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            documents,
            file,
            ensure_ascii=False
        )

    print(
        "Metadata saved:",
        METADATA_FILE
    )


if __name__ == "__main__":

    documents = load_corpus()

    create_index(
        documents
    )

    print(
        "\nControlled FAISS index construction completed!"
    )