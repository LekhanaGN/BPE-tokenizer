import csv
import time
import tiktoken

from pathlib import Path
from statistics import median

from tokenizer import BasicTokenizer, RegexTokenizer


CUSTOM_VOCAB_SIZE = 512

REPEATS = 20


TEST_DATA = {
    "English": (
        "Artificial intelligence and machine learning "
        "are transforming modern technology."
    ),

    "Kannada": (
        "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಮತ್ತು ಯಂತ್ರ ಕಲಿಕೆಯು "
        "ಆಧುನಿಕ ತಂತ್ರಜ್ಞಾನವನ್ನು ಬದಲಾಯಿಸುತ್ತಿವೆ."
    ),

    "Hindi": (
        "कृत्रिम बुद्धिमत्ता और मशीन लर्निंग "
        "आधुनिक तकनीक को बदल रहे हैं।"
    ),

    "Chinese": (
        "人工智能和机器学习正在改变现代技术。"
    ),

    "Arabic": (
        "الذكاء الاصطناعي وتعلم الآلة "
        "يغيران التكنولوجيا الحديثة."
    ),

    "Emoji": (
        "Hello 😊 Technology 💻 AI 🚀 "
        "Programming 🔥 World 🌍"
    ),

    "Numbers": (
        "1234567890 9876543210 "
        "2026 3.14159 1000000"
    ),

    "Code": (
        "def fibonacci(n):\n"
        "    if n <= 1:\n"
        "        return n\n"
        "    return fibonacci(n-1) + fibonacci(n-2)\n"
    ),

    "Mixed": (
        "Hello ಕನ್ನಡ नमस्ते 你好 "
        "Python123 😊 AI!@#"
    ),

    "URL": (
        "https://example.com/api/v1/users?id=123"
    ),

    "Whitespace": (
        "hello   world\n\nPython\tProgramming"
    )
}


class TiktokenAdapter:

    def __init__(self, encoding_name):

        self.name = encoding_name

        self.tokenizer = tiktoken.get_encoding(
            encoding_name
        )

        self.vocab_size = self.tokenizer.n_vocab

    def encode(self, text):

        return self.tokenizer.encode_ordinary(text)

    def decode(self, tokens):

        return self.tokenizer.decode(tokens)

    def token_bytes(self, token_id):

        return self.tokenizer.decode_single_token_bytes(
            token_id
        )


def measure_time(function):

    result = function()

    times = []

    for _ in range(REPEATS):

        start = time.perf_counter()

        result = function()

        elapsed = time.perf_counter() - start

        times.append(elapsed)

    return result, median(times)


def prepare_tokenizers():

    corpus = Path("data/corpus.txt").read_text(
        encoding="utf-8"
    )

    print(
        "Training corpus size:",
        len(corpus.encode("utf-8")),
        "bytes"
    )

    print("\nTraining BasicTokenizer...")

    basic = BasicTokenizer()

    basic.train(
        corpus,
        vocab_size=CUSTOM_VOCAB_SIZE
    )

    print("\nTraining RegexTokenizer...")

    regex_tokenizer = RegexTokenizer()

    regex_tokenizer.train(
        corpus,
        vocab_size=CUSTOM_VOCAB_SIZE
    )

    print("\nLoading cl100k_base...")

    cl100k = TiktokenAdapter("cl100k_base")

    print("\nLoading o200k_base...")

    o200k = TiktokenAdapter("o200k_base")

    return {
        "BasicTokenizer": basic,
        "RegexTokenizer": regex_tokenizer,
        "cl100k_base": cl100k,
        "o200k_base": o200k
    }


def get_vocab_size(tokenizer):

    if isinstance(tokenizer, TiktokenAdapter):

        return tokenizer.vocab_size

    return len(tokenizer.vocab)


def get_token_bytes(tokenizer, token_id):

    if isinstance(tokenizer, TiktokenAdapter):

        return tokenizer.token_bytes(token_id)

    return tokenizer.vocab[token_id]


def calculate_metrics(
    name,
    tokenizer,
    category,
    text
):

    tokens, encoding_time = measure_time(
        lambda: tokenizer.encode(text)
    )

    decoded, decoding_time = measure_time(
        lambda: tokenizer.decode(tokens)
    )

    byte_count = len(text.encode("utf-8"))

    character_count = len(text)

    word_count = len(text.split())

    token_count = len(tokens)

    compression_ratio = (
        byte_count / token_count
        if token_count else 0
    )

    characters_per_token = (
        character_count / token_count
        if token_count else 0
    )

    fertility = None

    if category in {
        "English",
        "Kannada",
        "Hindi",
        "Arabic"
    } and word_count:

        fertility = token_count / word_count

    encoding_speed = (
        token_count / encoding_time
        if encoding_time else 0
    )

    decoding_speed = (
        token_count / decoding_time
        if decoding_time else 0
    )

    byte_throughput = (
        byte_count / encoding_time
        if encoding_time else 0
    )

    return {
        "tokenizer": name,

        "category": category,

        "vocab_size": get_vocab_size(tokenizer),

        "original_bytes": byte_count,

        "character_count": character_count,

        "word_count": word_count,

        "token_count": token_count,

        "compression_ratio": round(
            compression_ratio, 4
        ),

        "characters_per_token": round(
            characters_per_token, 4
        ),

        "fertility": (
            round(fertility, 4)
            if fertility is not None
            else ""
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
            byte_throughput, 2
        ),

        "round_trip_success": decoded == text
    }


def save_results(results):

    output_dir = Path("results")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "gpt_comparison.csv"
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


def print_results(results):

    print("\n" + "=" * 100)

    print("GPT TOKENIZER COMPARISON")

    print("=" * 100)

    print(
        f"{'Tokenizer':<18}"
        f"{'Category':<13}"
        f"{'Vocab':<10}"
        f"{'Bytes':<8}"
        f"{'Tokens':<8}"
        f"{'Ratio':<10}"
        f"{'Encode(ms)':<15}"
        f"{'Correct':<8}"
    )

    print("-" * 100)

    for row in results:

        print(
            f"{row['tokenizer']:<18}"
            f"{row['category']:<13}"
            f"{row['vocab_size']:<10}"
            f"{row['original_bytes']:<8}"
            f"{row['token_count']:<8}"
            f"{row['compression_ratio']:<10.2f}"
            f"{row['encoding_time_ms']:<15.5f}"
            f"{str(row['round_trip_success']):<8}"
        )


def print_overall_summary(results, tokenizers):

    print("\n" + "=" * 80)

    print("OVERALL SUMMARY")

    print("=" * 80)

    print(
        f"{'Tokenizer':<18}"
        f"{'Bytes':<10}"
        f"{'Tokens':<10}"
        f"{'Ratio':<12}"
        f"{'Accuracy':<12}"
    )

    for name in tokenizers:

        rows = [
            row for row in results
            if row["tokenizer"] == name
        ]

        total_bytes = sum(
            row["original_bytes"]
            for row in rows
        )

        total_tokens = sum(
            row["token_count"]
            for row in rows
        )

        successful = sum(
            row["round_trip_success"]
            for row in rows
        )

        ratio = (
            total_bytes / total_tokens
            if total_tokens else 0
        )

        accuracy = (
            successful / len(rows) * 100
        )

        print(
            f"{name:<18}"
            f"{total_bytes:<10}"
            f"{total_tokens:<10}"
            f"{ratio:<12.4f}"
            f"{accuracy:<12.2f}"
        )

    successful = sum(
        row["round_trip_success"]
        for row in results
    )

    print("\nTotal benchmark cases:", len(results))

    print("Successful round trips:", successful)

    print(
        f"Overall accuracy: "
        f"{successful / len(results) * 100:.2f}%"
    )


def inspect_tokens(tokenizers):

    samples = [
        "Hello world",
        "ಕನ್ನಡ",
        "नमस्ते",
        "Hello 😊"
    ]

    for text in samples:

        print("\n" + "=" * 60)

        print("Input:", repr(text))

        print("=" * 60)

        for name, tokenizer in tokenizers.items():

            tokens = tokenizer.encode(text)

            representations = [
                get_token_bytes(tokenizer, token)
                for token in tokens
            ]

            print("\nTokenizer:", name)

            print("Token IDs:", tokens)

            print("Token bytes:", representations)

            print("Token count:", len(tokens))


def main():

    tokenizers = prepare_tokenizers()

    results = []

    for name, tokenizer in tokenizers.items():

        print("\nBenchmarking:", name)

        for category, text in TEST_DATA.items():

            result = calculate_metrics(
                name,
                tokenizer,
                category,
                text
            )

            results.append(result)

    print_results(results)

    print_overall_summary(results, tokenizers)

    inspect_tokens(tokenizers)

    save_results(results)


if __name__ == "__main__":
    main()