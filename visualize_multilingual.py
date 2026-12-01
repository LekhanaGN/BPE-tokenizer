import csv

import matplotlib.pyplot as plt

from pathlib import Path


RESULTS_DIR = Path("results")


def load_csv(filename):

    with open(
        RESULTS_DIR / filename,
        "r",
        encoding="utf-8"
    ) as file:

        return list(csv.DictReader(file))


def plot_metric(
    results,
    metric,
    title,
    ylabel,
    filename
):

    tokenizers = list(dict.fromkeys(
        row["tokenizer"]
        for row in results
    ))

    languages = list(dict.fromkeys(
        row["language"]
        for row in results
    ))

    lookup = {
        (row["tokenizer"], row["language"]): row
        for row in results
    }

    positions = list(range(len(languages)))

    width = 0.8 / len(tokenizers)

    plt.figure(figsize=(12, 6))

    for i, name in enumerate(tokenizers):

        offsets = [
            position + (
                i - (len(tokenizers) - 1) / 2
            ) * width
            for position in positions
        ]

        values = [
            float(lookup[(name, language)][metric])
            for language in languages
        ]

        plt.bar(
            offsets,
            values,
            width=width,
            label=name
        )

    plt.xticks(positions, languages)

    plt.title(title)

    plt.ylabel(ylabel)

    plt.legend()

    plt.grid(
        axis="y",
        alpha=0.3,
        linestyle="--"
    )

    plt.tight_layout()

    output = RESULTS_DIR / filename

    plt.savefig(output, dpi=200)

    plt.close()

    print("Saved:", output)


def plot_indic_improvement(results):

    sizes = sorted({
        int(row["vocab_size"])
        for row in results
        if row["tokenizer"] == "regex"
    })

    languages = ["English", "Kannada", "Hindi"]

    lookup = {
        (
            row["tokenizer"],
            row["language"],
            int(row["vocab_size"])
        ): row
        for row in results
    }

    plt.figure(figsize=(10, 6))

    for language in languages:

        reductions = []

        for size in sizes:

            regex_count = int(
                lookup[
                    ("regex", language, size)
                ]["total_tokens"]
            )

            indic_count = int(
                lookup[
                    ("indic", language, size)
                ]["total_tokens"]
            )

            reduction = (
                (regex_count - indic_count)
                / regex_count * 100
            )

            reductions.append(reduction)

        plt.plot(
            sizes,
            reductions,
            marker="o",
            label=language
        )

    plt.axhline(
        y=0,
        linestyle="--",
        linewidth=1
    )

    plt.title(
        "IndicTokenizer Token Count Reduction"
    )

    plt.xlabel("Vocabulary size")

    plt.ylabel("Token count reduction (%)")

    plt.xticks(sizes)

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    output = (
        RESULTS_DIR / "indic_improvement.png"
    )

    plt.savefig(output, dpi=200)

    plt.close()

    print("Saved:", output)


def main():

    results = load_csv(
        "multilingual_test.csv"
    )

    controlled = load_csv(
        "multilingual_controlled.csv"
    )

    plot_metric(
        results,
        "fertility",
        "Multilingual Token Fertility",
        "Tokens per word",
        "multilingual_comparison.png"
    )

    plot_metric(
        results,
        "compression_ratio",
        "Multilingual Compression Ratio",
        "UTF-8 bytes per token",
        "multilingual_compression.png"
    )

    plot_metric(
        results,
        "total_tokens",
        "Multilingual Token Count",
        "Number of tokens",
        "multilingual_tokens.png"
    )

    plot_metric(
        results,
        "encoding_bytes_per_sec",
        "Multilingual Encoding Throughput",
        "Bytes per second",
        "multilingual_speed.png"
    )

    plot_indic_improvement(controlled)

    print("\nAll graphs generated successfully!")


if __name__ == "__main__":
    main()