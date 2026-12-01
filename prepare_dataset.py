import json
import random
import hashlib

from pathlib import Path
from datasets import load_dataset


DATASET_NAME = "wikimedia/wikipedia"

SNAPSHOT = "20231101"

LANGUAGES = {
    "en": "English",
    "kn": "Kannada",
    "hi": "Hindi"
}

ARTICLES_PER_LANGUAGE = 1000

MAX_ARTICLE_CHARS = 2000

MIN_ARTICLE_CHARS = 100

SEED = 42

OUTPUT_DIR = Path("data/wikipedia")


def clean_text(text):

    text = text.replace("\r\n", "\n")

    text = text.replace("\x00", "")

    return text.strip()


def collect_articles(language):

    print("\nDownloading:", LANGUAGES[language])

    dataset = load_dataset(
        DATASET_NAME,
        f"{SNAPSHOT}.{language}",
        split="train",
        streaming=True
    )

    dataset = dataset.shuffle(
        seed=SEED,
        buffer_size=2000
    )

    articles = []

    seen_ids = set()

    seen_hashes = set()

    for article in dataset:

        text = clean_text(article["text"])

        if len(text) < MIN_ARTICLE_CHARS:
            continue

        text = text[:MAX_ARTICLE_CHARS]

        article_id = str(article["id"])

        text_hash = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

        if article_id in seen_ids:
            continue

        if text_hash in seen_hashes:
            continue

        seen_ids.add(article_id)

        seen_hashes.add(text_hash)

        articles.append({
            "id": article_id,
            "language": language,
            "title": article["title"],
            "url": article["url"],
            "text": text
        })

        if len(articles) % 100 == 0:

            print(
                f"Collected {len(articles)}"
                f"/{ARTICLES_PER_LANGUAGE}"
            )

        if len(articles) >= ARTICLES_PER_LANGUAGE:
            break

    if len(articles) < ARTICLES_PER_LANGUAGE:

        raise RuntimeError(
            f"Insufficient articles for {language}"
        )

    return articles


def split_articles(articles):

    random.Random(SEED).shuffle(articles)

    total = len(articles)

    train_end = int(total * 0.8)

    validation_end = int(total * 0.9)

    return {
        "train": articles[:train_end],

        "validation": articles[
            train_end:validation_end
        ],

        "test": articles[validation_end:]
    }


def save_jsonl(records, output_path):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


def calculate_statistics(records):

    total_bytes = sum(
        len(record["text"].encode("utf-8"))
        for record in records
    )

    total_characters = sum(
        len(record["text"])
        for record in records
    )

    total_words = sum(
        len(record["text"].split())
        for record in records
    )

    return {
        "articles": len(records),
        "bytes": total_bytes,
        "characters": total_characters,
        "words": total_words
    }


def main():

    metadata = {
        "dataset": DATASET_NAME,

        "snapshot": SNAPSHOT,

        "seed": SEED,

        "source": (
            "https://huggingface.co/"
            "datasets/wikimedia/wikipedia"
        ),

        "max_article_chars": MAX_ARTICLE_CHARS,

        "languages": {}
    }

    for language in LANGUAGES:

        articles = collect_articles(language)

        splits = split_articles(articles)

        metadata["languages"][language] = {}

        for split_name, records in splits.items():

            output_path = (
                OUTPUT_DIR
                / language
                / f"{split_name}.jsonl"
            )

            save_jsonl(records, output_path)

            statistics = calculate_statistics(records)

            metadata["languages"][language][
                split_name
            ] = statistics

            print(
                LANGUAGES[language],
                split_name,
                statistics
            )

    metadata_path = OUTPUT_DIR / "metadata.json"

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nDataset preparation completed!")

    print("Metadata saved to:", metadata_path)


if __name__ == "__main__":
    main()