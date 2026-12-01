import csv
import json
import time
import tiktoken

from pathlib import Path
from statistics import mean, median

from tokenizer import (
    BasicTokenizer,
    RegexTokenizer,
    IndicTokenizer
)


DATA_DIR = Path("data/wikipedia")

MODEL_DIR = Path("models/multilingual")

RESULTS_DIR = Path("results")

LANGUAGES = {
    "en": "English",
    "kn": "Kannada",
    "hi": "Hindi"
}

MAX_EVALUATION_CHARS = 1000

REPEATS = 3


TOKENIZERS = {
    "basic": BasicTokenizer,
    "regex": RegexTokenizer,
    "indic": IndicTokenizer
}


class GPTAdapter:

    def __init__(self, name):

        self.encoding = tiktoken.get_encoding(name)

        self.vocab_size = self.encoding.n_vocab

    def encode(self, text):

        return self.encoding.encode_ordinary(text)

    def decode(self, tokens):

        return self.encoding.decode(tokens)


def load_texts(language, split):

    path = DATA_DIR / language / f"{split}.jsonl"

    with open(path, "r", encoding="utf-8") as file:

        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    return [
        record["text"][:MAX_EVALUATION_CHARS]
        for record in records
    ]


def measure_time(function):

    result = function()

    times = []

    for _ in range(REPEATS):

        start = time.perf_counter()

        result = function()

        times.append(
            time.perf_counter() - start
        )

    return result, median(times)


def load_custom_model(name, path):

    tokenizer = TOKENIZERS[name]()

    tokenizer.load(path)

    return tokenizer


def evaluate(
    name,
    tokenizer,
    language,
    texts,
    vocab_size,
    split
):

    total_bytes = 0
    total_chars = 0
    total_words = 0
    total_tokens = 0

    encoding_time = 0
    decoding_time = 0

    successful = 0

    for text in texts:

        tokens, encode_time = measure_time(
            lambda: tokenizer.encode(text)
        )

        decoded, decode_time = measure_time(
            lambda: tokenizer.decode(tokens)
        )

        total_bytes += len(text.encode("utf-8"))

        total_chars += len(text)

        total_words += len(text.split())

        total_tokens += len(tokens)

        encoding_time += encode_time

        decoding_time += decode_time

        if decoded == text:
            successful += 1

    return {
        "tokenizer": name,

        "language": LANGUAGES[language],

        "split": split,

        "vocab_size": vocab_size,

        "samples": len(texts),

        "total_bytes": total_bytes,

        "total_characters": total_chars,

        "total_words": total_words,

        "total_tokens": total_tokens,

        "compression_ratio": round(
            total_bytes / total_tokens, 4
        ),

        "characters_per_token": round(
            total_chars / total_tokens, 4
        ),

        "fertility": round(
            total_tokens / total_words, 4
        ),

        "encoding_time_sec": round(
            encoding_time, 6
        ),

        "decoding_time_sec": round(
            decoding_time, 6
        ),

        "encoding_bytes_per_sec": round(
            total_bytes / encoding_time, 2
        ),

        "encoding_tokens_per_sec": round(
            total_tokens / encoding_time, 2
        ),

        "decoding_tokens_per_sec": round(
            total_tokens / decoding_time, 2
        ),

        "round_trip_accuracy": round(
            successful / len(texts) * 100,
            2
        )
    }


def save_csv(results, filename):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    path = RESULTS_DIR / filename

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()

        writer.writerows(results)

    print("\nSaved:", path)


def evaluate_model(
    name,
    tokenizer,
    vocab_size,
    split,
    text_sets
):

    results = []

    for language in LANGUAGES:

        print(
            "Evaluating:",
            name,
            vocab_size,
            LANGUAGES[language],
            split
        )

        result = evaluate(
            name,
            tokenizer,
            language,
            text_sets[language],
            vocab_size,
            split
        )

        results.append(result)

    return results


def select_best_models(validation_results):

    selected = {}

    for name in TOKENIZERS:

        sizes = sorted({
            row["vocab_size"]
            for row in validation_results
            if row["tokenizer"] == name
        })

        scores = {}

        for size in sizes:

            rows = [
                row for row in validation_results

                if row["tokenizer"] == name
                and row["vocab_size"] == size
            ]

            scores[size] = mean(
                row["fertility"]
                for row in rows
            )

        best_size = min(
            scores,
            key=lambda size: (
                scores[size], size
            )
        )

        selected[name] = best_size

        print(
            "\nSelected:",
            name,
            best_size,
            "Average fertility:",
            round(scores[best_size], 4)
        )

    return selected


def print_summary(results):

    print("\n" + "=" * 90)

    print("MULTILINGUAL EVALUATION")

    print("=" * 90)

    print(
        f"{'Tokenizer':<18}"
        f"{'Language':<12}"
        f"{'Vocab':<10}"
        f"{'Tokens':<12}"
        f"{'Ratio':<10}"
        f"{'Fertility':<12}"
        f"{'Accuracy':<10}"
    )

    for row in results:

        print(
            f"{row['tokenizer']:<18}"
            f"{row['language']:<12}"
            f"{row['vocab_size']:<10}"
            f"{row['total_tokens']:<12}"
            f"{row['compression_ratio']:<10.2f}"
            f"{row['fertility']:<12.2f}"
            f"{row['round_trip_accuracy']:<10.2f}"
        )


def main():

    metadata = json.loads(
        (
            MODEL_DIR / "training_metadata.json"
        ).read_text(encoding="utf-8")
    )

    model_records = metadata["models"]

    if any(
        record["actual_vocab_size"]
        != record["requested_vocab_size"]
        for record in model_records
    ):

        raise ValueError(
            "Some models stopped before reaching "
            "their requested vocabulary size. "
            "Increase the training corpus size."
        )

    validation_texts = {
        language: load_texts(
            language, "validation"
        )
        for language in LANGUAGES
    }

    validation_results = []

    for record in model_records:

        name = record["tokenizer"]

        tokenizer = load_custom_model(
            name,
            record["model"]
        )

        validation_results.extend(
            evaluate_model(
                name,
                tokenizer,
                record["actual_vocab_size"],
                "validation",
                validation_texts
            )
        )

    save_csv(
        validation_results,
        "multilingual_validation.csv"
    )

    selected = select_best_models(
        validation_results
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        RESULTS_DIR / "selected_models.json"
    ).write_text(
        json.dumps(selected, indent=4),
        encoding="utf-8"
    )

    test_texts = {
        language: load_texts(language, "test")
        for language in LANGUAGES
    }

    test_results = []

    controlled_results = []

    for record in model_records:

        name = record["tokenizer"]

        size = record["actual_vocab_size"]

        tokenizer = load_custom_model(
            name,
            record["model"]
        )

        rows = evaluate_model(
            name,
            tokenizer,
            size,
            "test",
            test_texts
        )

        controlled_results.extend(rows)

        if size == selected[name]:

            test_results.extend(rows)

    for name in ["cl100k_base", "o200k_base"]:

        tokenizer = GPTAdapter(name)

        test_results.extend(
            evaluate_model(
                name,
                tokenizer,
                tokenizer.vocab_size,
                "test",
                test_texts
            )
        )

    save_csv(
        controlled_results,
        "multilingual_controlled.csv"
    )

    save_csv(
        test_results,
        "multilingual_test.csv"
    )

    print_summary(test_results)

    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()