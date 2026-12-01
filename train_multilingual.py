import json
import time
import random
import hashlib
import argparse

from pathlib import Path

from tokenizer import (
    BasicTokenizer,
    RegexTokenizer,
    IndicTokenizer
)


DATA_DIR = Path("data/wikipedia")

MODEL_DIR = Path("models/multilingual")

LANGUAGES = ["en", "kn", "hi"]

VOCAB_SIZES = [512, 1024, 2048]

BYTES_PER_LANGUAGE = 30000

SEED = 42


TOKENIZERS = {
    "basic": BasicTokenizer,
    "regex": RegexTokenizer,
    "indic": IndicTokenizer
}


def load_records(language, split):

    path = DATA_DIR / language / f"{split}.jsonl"

    with open(path, "r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def truncate_utf8(text, byte_limit):

    return text.encode("utf-8")[
        :byte_limit
    ].decode(
        "utf-8",
        errors="ignore"
    )


def build_language_corpus(language, byte_budget):

    records = load_records(language, "train")

    rng = random.Random(SEED)

    rng.shuffle(records)

    parts = []

    total_bytes = 0

    for record in records:

        remaining = byte_budget - total_bytes

        if remaining <= 1:
            break

        text = truncate_utf8(
            record["text"],
            remaining - 1
        )

        if not text:
            continue

        part = text + "\n"

        parts.append(part)

        total_bytes += len(
            part.encode("utf-8")
        )

    corpus = "".join(parts)

    print(
        language,
        "training bytes:",
        total_bytes
    )

    if total_bytes < byte_budget - 4:

        raise RuntimeError(
            f"Insufficient training text for {language}"
        )

    return corpus


def build_multilingual_corpus(byte_budget):

    parts = [
        build_language_corpus(
            language,
            byte_budget
        )
        for language in LANGUAGES
    ]

    return "".join(parts)


def train_model(
    name,
    tokenizer_class,
    corpus,
    vocab_size
):

    print("\n" + "=" * 60)

    print("Tokenizer:", name)

    print("Requested vocabulary:", vocab_size)

    tokenizer = tokenizer_class()

    start = time.perf_counter()

    tokenizer.train(
        corpus,
        vocab_size=vocab_size,
        verbose=False
    )

    elapsed = time.perf_counter() - start

    prefix = MODEL_DIR / f"{name}_{vocab_size}"

    tokenizer.save(prefix)

    print(
        "Training time:",
        round(elapsed, 4),
        "seconds"
    )

    return {
        "tokenizer": name,

        "requested_vocab_size": vocab_size,

        "actual_vocab_size": len(tokenizer.vocab),

        "learned_merges": len(tokenizer.merges),

        "training_time_sec": round(elapsed, 6),

        "model": f"{prefix}.model.json"
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a smaller initial experiment"
    )

    args = parser.parse_args()

    if args.quick:

        byte_budget = 5000

        vocab_sizes = [512]

    else:

        byte_budget = BYTES_PER_LANGUAGE

        vocab_sizes = VOCAB_SIZES

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    corpus = build_multilingual_corpus(
        byte_budget
    )

    corpus_bytes = corpus.encode("utf-8")

    print(
        "\nTotal training bytes:",
        len(corpus_bytes)
    )

    corpus_path = (
        MODEL_DIR / "training_corpus.txt"
    )

    corpus_path.write_bytes(corpus_bytes)

    results = []

    for name, tokenizer_class in TOKENIZERS.items():

        for vocab_size in vocab_sizes:

            result = train_model(
                name,
                tokenizer_class,
                corpus,
                vocab_size
            )

            results.append(result)

    metadata = {
        "quick_mode": args.quick,

        "seed": SEED,

        "training_bytes": len(corpus_bytes),

        "bytes_per_language_budget": byte_budget,

        "corpus_sha256": hashlib.sha256(
            corpus_bytes
        ).hexdigest(),

        "vocab_sizes": vocab_sizes,

        "models": results
    }

    metadata_path = MODEL_DIR / "training_metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    print("\nAll models trained successfully!")

    print("Total models:", len(results))


if __name__ == "__main__":
    main()