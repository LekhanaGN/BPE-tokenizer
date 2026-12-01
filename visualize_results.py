import csv
import matplotlib.pyplot as plt

from pathlib import Path


RESULTS_DIR = Path("results")

CSV_PATH = RESULTS_DIR / "gpt_comparison.csv"


TOKENIZERS = [
    "BasicTokenizer",
    "RegexTokenizer",
    "cl100k_base",
    "o200k_base"
]


COLORS = [
    "#3B82F6",
    "#16A34A",
    "#F59E0B",
    "#8B5CF6"
]


def load_results():

    with open(
        CSV_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return list(csv.DictReader(file))


def grouped_bar_chart(
    results,
    metric,
    title,
    ylabel,
    filename,
    selected_categories=None
):

    categories = list(dict.fromkeys(
        row["category"]
        for row in results
    ))

    if selected_categories is not None:

        categories = [
            category
            for category in categories
            if category in selected_categories
        ]

    lookup = {
        (row["tokenizer"], row["category"]): row
        for row in results
    }

    positions = list(range(len(categories)))

    width = 0.2

    plt.figure(figsize=(15, 7))

    for i, tokenizer in enumerate(TOKENIZERS):

        values = []

        for category in categories:

            row = lookup[(tokenizer, category)]

            values.append(float(row[metric]))

        offsets = [
            position + (i - 1.5) * width
            for position in positions
        ]

        plt.bar(
            offsets,
            values,
            width=width,
            label=tokenizer,
            color=COLORS[i]
        )

    plt.xticks(
        positions,
        categories,
        rotation=30,
        ha="right"
    )

    plt.title(title)

    plt.ylabel(ylabel)

    plt.xlabel("Input category")

    plt.legend()

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    plt.tight_layout()

    output_path = RESULTS_DIR / filename

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("Graph saved:", output_path)


def main():

    if not CSV_PATH.exists():

        raise FileNotFoundError(
            "Run compare_gpt.py before generating graphs"
        )

    results = load_results()

    grouped_bar_chart(
        results=results,
        metric="compression_ratio",
        title="Tokenizer Compression Ratio Comparison",
        ylabel="UTF-8 bytes per token",
        filename="compression_comparison.png"
    )

    grouped_bar_chart(
        results=results,
        metric="token_count",
        title="Token Count Comparison",
        ylabel="Number of tokens",
        filename="token_count_comparison.png"
    )

    grouped_bar_chart(
        results=results,
        metric="encoding_bytes_per_sec",
        title="Encoding Throughput Comparison",
        ylabel="Input bytes per second",
        filename="encoding_speed.png"
    )

    grouped_bar_chart(
        results=results,
        metric="fertility",
        title="Multilingual Token Fertility Comparison",
        ylabel="Tokens per word",
        filename="language_fertility.png",
        selected_categories=[
            "English",
            "Kannada",
            "Hindi",
            "Arabic"
        ]
    )

    print("\nAll graphs generated successfully!")


if __name__ == "__main__":
    main()