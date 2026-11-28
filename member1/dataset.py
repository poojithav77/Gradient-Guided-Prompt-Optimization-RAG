from datasets import load_dataset
import os


DATA_DIR = "data"


def load_hotpotqa():

    print("Loading HotpotQA fullwiki dataset...")

    dataset = load_dataset(
        "hotpotqa/hotpot_qa",
        "fullwiki"
    )

    return dataset


def create_splits(dataset):

    print("\nCreating project splits...")

    # Original training data
    train_data = dataset["train"]

    # Split original training data:
    # 90% training
    # 10% optimization
    split = train_data.train_test_split(
        test_size=0.10,
        seed=42
    )

    training = split["train"]
    optimization = split["test"]

    # Keep official validation and test sets separate
    validation = dataset["validation"]
    test = dataset["test"]

    print("\nFinal project splits:")

    print("Training      :", len(training))
    print("Optimization  :", len(optimization))
    print("Validation    :", len(validation))
    print("Test          :", len(test))

    return (
        training,
        optimization,
        validation,
        test
    )


def save_split(data, name):

    os.makedirs(
        DATA_DIR,
        exist_ok=True
    )

    output_path = os.path.join(
        DATA_DIR,
        name
    )

    print(
        f"\nSaving {name}..."
    )

    data.to_json(
        output_path,
        orient="records",
        lines=True
    )

    print(
        f"Saved: {output_path}"
    )


if __name__ == "__main__":

    dataset = load_hotpotqa()

    training, optimization, validation, test = \
        create_splits(dataset)

    save_split(
        training,
        "train.jsonl"
    )

    save_split(
        optimization,
        "optimization.jsonl"
    )

    save_split(
        validation,
        "validation.jsonl"
    )

    save_split(
        test,
        "test.jsonl"
    )

    print("\nDataset preparation completed!")