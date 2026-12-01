import csv
import time

from pathlib import Path
from statistics import median

from tokenizer import BasicTokenizer, RegexTokenizer


VOCAB_SIZES = [256, 300, 400, 512]

REPEATS = 10


TEST_DATA = {
    "English": (
        "Machine learning and natural language processing "
        "are important fields of artificial intelligence."
    ),

    "Kannada": (
        "ಕನ್ನಡ ಭಾಷೆ ಸುಂದರವಾಗಿದೆ. "
        "ಕಂಪ್ಯೂಟರ್ ವಿಜ್ಞಾನ ಮತ್ತು ತಂತ್ರಜ್ಞಾನ."
    ),

    "Hindi": (
        "कृत्रिम बुद्धिमत्ता और मशीन लर्निंग "
        "महत्वपूर्ण तकनीक हैं।"
    ),

    "Chinese": (
        "人工智能和机器学习是重要的技术。"
    ),

    "Arabic": (
        "الذكاء الاصطناعي وتعلم الآلة "
        "من التقنيات المهمة."
    ),

    "Emoji": (
        "Hello 😊 Python 💻 AI 🚀 Technology 🔥"
    ),

    "Numbers": (
        "1234567890 9876543210 2026 100 200 300"
    ),

    "Code": (
        "def add(a, b):\n"
        "    return a + b\n"
        "print(add(10, 20))"
    ),

    "Mixed": (
        "Hello ಕನ್ನಡ नमस्ते 你好 😊 "
        "Python123 AI!@#"
    )
}


def load_corpus():

    path = Path("data/corpus.txt")

    return path.read_text(
        encoding="utf-8"
    )


def measure_time(function, repeats=REPEATS):

    times = []

    result = function()

    for _ in range(repeats):

        start = time.perf_counter()

        result = function()

        end = time.perf_counter()

        times.append(end - start)

    return result, median(times)


def benchmark_tokenizer(
    tokenizer,
    text,
    category,
    requested_vocab_size,
    training_time
):

    encoded, encoding_time = measure_time(
        lambda: tokenizer.encode(text)
    )

    decoded, decoding_time = measure_time(
        lambda: tokenizer.decode(encoded)
    )

    byte_count = len(text.encode("utf-8"))

    token_count = len(encoded)

    compression_ratio = (
        byte_count / token_count
        if token_count else 0
    )

    encoding_speed = (
        token_count / encoding_time
        if encoding_time else 0
    )

    decoding_speed = (
        token_count / decoding_time
        if decoding_time else 0
    )

    input_speed = (
        byte_count / encoding_time
        if encoding_time else 0
    )

    return {
        "tokenizer": type(tokenizer).__name__,

        "category": category,

        "requested_vocab_size": requested_vocab_size,

        "actual_vocab_size": len(tokenizer.vocab),

        "training_time_sec": round(
            training_time, 6
        ),

        "original_bytes": byte_count,

        "token_count": token_count,

        "compression_ratio": round(
            compression_ratio, 4
        ),

        "encoding_time_ms": round(
            encoding_time * 1000, 6
        ),

        "decoding_time_ms": round(
            decoding_time * 1000, 6
        ),

        "encoding_tokens_per_sec": round(
            encoding_speed, 2
        ),

        "decoding_tokens_per_sec": round(
            decoding_speed, 2
        ),

        "encoding_bytes_per_sec": round(
            input_speed, 2
        ),

        "round_trip_success": decoded == text
    }


def save_results(results):

    output_directory = Path("results")

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_directory / "benchmark.csv"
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


def print_summary(results):

    print("\n" + "=" * 90)

    print("BENCHMARK SUMMARY")

    print("=" * 90)

    print(
        f"{'Tokenizer':<18}"
        f"{'Vocab':<8}"
        f"{'Language':<12}"
        f"{'Bytes':<8}"
        f"{'Tokens':<8}"
        f"{'Ratio':<10}"
        f"{'Encode(ms)':<14}"
        f"{'Correct':<8}"
    )

    print("-" * 90)

    for row in results:

        print(
            f"{row['tokenizer']:<18}"
            f"{row['actual_vocab_size']:<8}"
            f"{row['category']:<12}"
            f"{row['original_bytes']:<8}"
            f"{row['token_count']:<8}"
            f"{row['compression_ratio']:<10.2f}"
            f"{row['encoding_time_ms']:<14.4f}"
            f"{str(row['round_trip_success']):<8}"
        )

    successful = sum(
        row["round_trip_success"]
        for row in results
    )

    accuracy = successful / len(results) * 100

    print("\nTotal benchmark cases:", len(results))

    print("Successful round trips:", successful)

    print(f"Round-trip accuracy: {accuracy:.2f}%")


def print_comparison(results):

    print("\n" + "=" * 75)

    print("TOKENIZER COMPARISON BY VOCABULARY SIZE")

    print("=" * 75)

    print(
        f"{'Tokenizer':<18}"
        f"{'Vocab':<8}"
        f"{'Total bytes':<14}"
        f"{'Total tokens':<15}"
        f"{'Compression':<14}"
    )

    for tokenizer_name in [
        "BasicTokenizer",
        "RegexTokenizer"
    ]:

        for vocab_size in VOCAB_SIZES:

            rows = [
                row for row in results
                if row["tokenizer"] == tokenizer_name
                and row["requested_vocab_size"] == vocab_size
            ]

            total_bytes = sum(
                row["original_bytes"]
                for row in rows
            )

            total_tokens = sum(
                row["token_count"]
                for row in rows
            )

            ratio = (
                total_bytes / total_tokens
                if total_tokens else 0
            )

            print(
                f"{tokenizer_name:<18}"
                f"{vocab_size:<8}"
                f"{total_bytes:<14}"
                f"{total_tokens:<15}"
                f"{ratio:<14.4f}"
            )


def main():

    corpus = load_corpus()

    print("Training corpus bytes:",
          len(corpus.encode("utf-8")))

    results = []

    for tokenizer_class in [
        BasicTokenizer,
        RegexTokenizer
    ]:

        for vocab_size in VOCAB_SIZES:

            print("\n" + "=" * 50)

            print(
                "Training:",
                tokenizer_class.__name__
            )

            print(
                "Requested vocabulary:",
                vocab_size
            )

            tokenizer = tokenizer_class()

            start = time.perf_counter()

            tokenizer.train(
                corpus,
                vocab_size=vocab_size,
                verbose=False
            )

            training_time = (
                time.perf_counter() - start
            )

            print(
                "Training time:",
                round(training_time, 6),
                "seconds"
            )

            for category, text in TEST_DATA.items():

                result = benchmark_tokenizer(
                    tokenizer,
                    text,
                    category,
                    vocab_size,
                    training_time
                )

                results.append(result)

    print_summary(results)

    print_comparison(results)

    save_results(results)


if __name__ == "__main__":
    main()