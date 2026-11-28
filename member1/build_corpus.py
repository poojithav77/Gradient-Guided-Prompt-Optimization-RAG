import json
import os

from datasets import load_dataset


OUTPUT_DIR = "data"

CORPUS_FILE = os.path.join(
    OUTPUT_DIR,
    "retrieval_corpus.json"
)


def load_hotpotqa():

    print("Loading HotpotQA...")

    dataset = load_dataset(
        "hotpotqa/hotpot_qa",
        "fullwiki"
    )

    return dataset["train"]


def build_corpus(dataset):

    print("\nBuilding retrieval corpus...")

    documents = []
    seen = set()

    for example in dataset:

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
        "\nUnique documents:",
        len(documents)
    )

    return documents


def save_corpus(documents):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    print("\nSaving corpus...")

    with open(
        CORPUS_FILE,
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
        "Corpus saved:",
        CORPUS_FILE
    )


if __name__ == "__main__":

    dataset = load_hotpotqa()

    documents = build_corpus(
        dataset
    )

    save_corpus(
        documents
    )

    print(
        "\nCorpus construction completed!"
    )