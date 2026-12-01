import csv
import time

from pathlib import Path
from statistics import median

from tokenizer import RegexTokenizer, IndicTokenizer


VOCAB_SIZES = [300, 400, 512]

REPEATS = 20


TEST_DATA = {
    "Kannada": [
        "ಕನ್ನಡ ನಮ್ಮ ಮಾತೃಭಾಷೆ.",
        "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಬಹಳ ಉಪಯುಕ್ತವಾಗಿದೆ.",
        "ಕಂಪ್ಯೂಟರ್ ವಿಜ್ಞಾನ ಮತ್ತು ತಂತ್ರಜ್ಞಾನ.",
        "ವಿದ್ಯಾರ್ಥಿಗಳು ಹೊಸ ವಿಷಯಗಳನ್ನು ಕಲಿಯುತ್ತಾರೆ.",
        "ನಮ್ಮ ದೇಶದ ಸಂಸ್ಕೃತಿ ಶ್ರೀಮಂತವಾಗಿದೆ."
    ],

    "Hindi": [
        "नमस्ते आप कैसे हैं?",
        "कृत्रिम बुद्धिमत्ता बहुत उपयोगी है।",
        "कंप्यूटर विज्ञान एक महत्वपूर्ण विषय है।",
        "विद्यार्थी नई तकनीक सीख रहे हैं।",
        "भारत की संस्कृति बहुत समृद्ध है।"
    ],

    "English": [
        "Artificial intelligence is useful.",
        "Computer science is an important subject.",
        "Students are learning new technologies.",
        "Natural language processing is interesting.",
        "Programming requires logical thinking."
    ],

    "Mixed": [
        "Hello ಕನ್ನಡ नमस्ते",
        "Python ಕಲಿಯುವುದು fun ಆಗಿದೆ.",
        "AI और machine learning",
        "Welcome 😊 ಕನ್ನಡ भाषा",
        "Technology 123 ಕನ್ನಡ Hindi"
    ]
}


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


def evaluate(
    tokenizer,
    category,
    texts,
    requested_vocab_size,
    training_time
):

    total_bytes = 0
    total_tokens = 0
    total_words = 0
    total_chunks = 0

    total_encoding_time = 0
    total_decoding_time = 0

    successful = 0

    for text in texts:

        chunks = tokenizer.split_text(text)

        tokens, encoding_time = measure_time(
            lambda: tokenizer.encode(text)
        )

        decoded, decoding_time = measure_time(
            lambda: tokenizer.decode(tokens)
        )

        total_bytes += len(
            text.encode("utf-8")
        )

        total_tokens += len(tokens)

        total_words += len(text.split())

        total_chunks += len(chunks)

        total_encoding_time += encoding_time

        total_decoding_time += decoding_time

        if decoded == text:
            successful += 1

    compression_ratio = (
        total_bytes / total_tokens
        if total_tokens else 0
    )

    fertility = (
        total_tokens / total_words
        if total_words else 0
    )

    throughput = (
        total_bytes / total_encoding_time
        if total_encoding_time else 0
    )

    return {
        "tokenizer": type(tokenizer).__name__,

        "category": category,

        "requested_vocab_size": requested_vocab_size,

        "actual_vocab_size": len(tokenizer.vocab),

        "test_samples": len(texts),

        "total_bytes": total_bytes,

        "total_words": total_words,

        "total_chunks": total_chunks,

        "total_tokens": total_tokens,

        "compression_ratio": round(
            compression_ratio, 4
        ),

        "fertility": round(
            fertility, 4
        ),

        "training_time_sec": round(
            training_time, 6
        ),

        "encoding_time_ms": round(
            total_encoding_time * 1000, 6
        ),

        "decoding_time_ms": round(
            total_decoding_time * 1000, 6
        ),

        "encoding_bytes_per_sec": round(
            throughput, 2
        ),

        "successful_round_trips": successful,

        "round_trip_accuracy": round(
            successful / len(texts) * 100,
            2
        )
    }


def save_results(results):

    output_dir = Path("results")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "indic_comparison.csv"
    )

    with open(
        output_path,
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

    print("\nResults saved to:", output_path)


def print_chunk_comparison():

    regex_tokenizer = RegexTokenizer()

    indic_tokenizer = IndicTokenizer()

    samples = [
        "ಕನ್ನಡ",
        "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ",
        "नमस्ते",
        "कृत्रिम बुद्धिमत्ता",
        "Hello world",
        "Hello ಕನ್ನಡ नमस्ते"
    ]

    print("\n--- CHUNK COMPARISON ---")

    for text in samples:

        print("\nInput:", text)

        print(
            "RegexTokenizer:",
            regex_tokenizer.split_text(text)
        )

        print(
            "IndicTokenizer:",
            indic_tokenizer.split_text(text)
        )


def print_results(results):

    print("\n" + "=" * 100)

    print("INDIC TOKENIZER COMPARISON")

    print("=" * 100)

    print(
        f"{'Tokenizer':<18}"
        f"{'Vocab':<8}"
        f"{'Language':<12}"
        f"{'Chunks':<10}"
        f"{'Tokens':<10}"
        f"{'Ratio':<10}"
        f"{'Fertility':<12}"
        f"{'Accuracy':<10}"
    )

    for row in results:

        print(
            f"{row['tokenizer']:<18}"
            f"{row['actual_vocab_size']:<8}"
            f"{row['category']:<12}"
            f"{row['total_chunks']:<10}"
            f"{row['total_tokens']:<10}"
            f"{row['compression_ratio']:<10.2f}"
            f"{row['fertility']:<12.2f}"
            f"{row['round_trip_accuracy']:<10.2f}"
        )


def print_improvements(results):

    print("\n" + "=" * 80)

    print("TOKEN COUNT REDUCTION")

    print("=" * 80)

    print(
        f"{'Vocab':<10}"
        f"{'Language':<12}"
        f"{'Regex':<12}"
        f"{'Indic':<12}"
        f"{'Reduction (%)':<18}"
    )

    for vocab_size in VOCAB_SIZES:

        for category in TEST_DATA:

            regex_result = next(
                row for row in results
                if row["tokenizer"] == "RegexTokenizer"
                and row["category"] == category
                and row["requested_vocab_size"] == vocab_size
            )

            indic_result = next(
                row for row in results
                if row["tokenizer"] == "IndicTokenizer"
                and row["category"] == category
                and row["requested_vocab_size"] == vocab_size
            )

            regex_count = regex_result["total_tokens"]

            indic_count = indic_result["total_tokens"]

            reduction = (
                (regex_count - indic_count)
                / regex_count * 100
                if regex_count else 0
            )

            print(
                f"{vocab_size:<10}"
                f"{category:<12}"
                f"{regex_count:<12}"
                f"{indic_count:<12}"
                f"{reduction:<18.2f}"
            )


def main():

    corpus = Path("data/corpus.txt").read_text(
        encoding="utf-8"
    )

    print_chunk_comparison()

    results = []

    for tokenizer_class in [
        RegexTokenizer,
        IndicTokenizer
    ]:

        for vocab_size in VOCAB_SIZES:

            tokenizer = tokenizer_class()

            print("\nTraining:", tokenizer_class.__name__)

            print("Vocabulary size:", vocab_size)

            start = time.perf_counter()

            tokenizer.train(
                corpus,
                vocab_size=vocab_size
            )

            training_time = (
                time.perf_counter() - start
            )

            for category, texts in TEST_DATA.items():

                result = evaluate(
                    tokenizer,
                    category,
                    texts,
                    vocab_size,
                    training_time
                )

                results.append(result)

    print_results(results)

    print_improvements(results)

    save_results(results)


if __name__ == "__main__":
    main()