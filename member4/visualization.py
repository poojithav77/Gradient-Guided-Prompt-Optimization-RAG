
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def load_json(filename):
    with (RESULTS / filename).open("r", encoding="utf-8") as file:
        return json.load(file)


def save_chart(filename):
    plt.tight_layout()
    plt.savefig(RESULTS / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", RESULTS / filename)


def position_bias_chart():
    data = load_json("position_bias_summary.json")

    flips = data["position_flips"]
    decisive = data["decisive_pairs"]
    rate = data["position_flip_rate"] * 100

    plt.figure(figsize=(7, 5))
    plt.bar(
        ["Position preference flips"],
        [rate],
        width=0.5
    )
    plt.ylim(0, 100)
    plt.ylabel("Flip rate (%)")
    plt.title("LLM Judge Position Bias Audit")
    plt.text(
        0, rate + 3,
        f"{rate:.2f}% ({flips}/{decisive} decisive pairs)",
        ha="center"
    )
    save_chart("position_bias.png")


def verbosity_bias_chart():
    data = load_json("verbosity_bias_summary.json")

    wins = data["verbose_answer_wins"]
    decisive = data["decisive_pairs"]
    rate = data["verbose_win_rate"] * 100

    plt.figure(figsize=(7, 5))
    plt.bar(
        ["Verbose answer wins"],
        [rate],
        width=0.5
    )
    plt.ylim(0, 100)
    plt.ylabel("Win rate among decisive comparisons (%)")
    plt.title("Controlled Verbosity / Redundancy Audit")
    plt.text(
        0, 3,
        f"{rate:.2f}% ({wins}/{decisive} decisive pairs)",
        ha="center"
    )
    save_chart("verbosity_bias.png")


def propagation_chart():
    data = load_json("bias_propagation_summary.json")
    breakdown = data["experiment_breakdown"]

    scalar = breakdown["scalar_feedback"]
    fault = breakdown["fault_specific"]

    labels = ["Scalar feedback", "Fault-specific feedback"]
    changes = [
        scalar["prompt_changes"],
        fault["prompt_changes"]
    ]
    records = [
        scalar["records"],
        fault["records"]
    ]

    percentages = [
        changes[i] / records[i] * 100 if records[i] else 0
        for i in range(2)
    ]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, percentages, width=0.5)
    plt.ylim(0, 100)
    plt.ylabel("Prompt change rate (%)")
    plt.title("Prompt Changes During Optimization")

    for bar, changed, total, percentage in zip(
        bars, changes, records, percentages
    ):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            percentage + 3,
            f"{changed}/{total} ({percentage:.1f}%)",
            ha="center"
        )

    save_chart("bias_propagation.png")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    position_bias_chart()
    verbosity_bias_chart()
    propagation_chart()

    print("\nAll three visualizations generated successfully.")


if __name__ == "__main__":
    main()
