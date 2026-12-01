from pathlib import Path

from tokenizer import IndicTokenizer


VOCAB_SIZE = 512


def main():

    corpus_path = Path("data/corpus.txt")

    corpus = corpus_path.read_text(
        encoding="utf-8"
    )

    tokenizer = IndicTokenizer()

    print("Training IndicTokenizer...")

    print(
        "Corpus size:",
        len(corpus.encode("utf-8")),
        "bytes"
    )

    tokenizer.train(
        corpus,
        vocab_size=VOCAB_SIZE,
        verbose=False
    )

    start_id = max(tokenizer.vocab) + 1

    tokenizer.register_special_tokens({
        "<|endoftext|>": start_id,
        "<|pad|>": start_id + 1,
        "<|bos|>": start_id + 2,
        "<|eos|>": start_id + 3,
        "<|user|>": start_id + 4,
        "<|assistant|>": start_id + 5,
        "<|system|>": start_id + 6
    })

    tokenizer.save("models/indic")

    samples = [
        "ಕನ್ನಡ",
        "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ",
        "नमस्ते",
        "कृत्रिम बुद्धिमत्ता",
        "Hello world",
        "Python123!!!",
        "Hello 😊",
        "<|bos|>ಕನ್ನಡ<|eos|>"
    ]

    print("\n--- IndicTokenizer Testing ---")

    for text in samples:

        tokens = tokenizer.encode(
            text,
            allowed_special="all"
        )

        decoded = tokenizer.decode(tokens)

        print("\nInput:", repr(text))

        print(
            "Regex chunks:",
            tokenizer.split_text(text)
        )

        print("Token IDs:", tokens)

        print("Token count:", len(tokens))

        print("Decoded:", repr(decoded))

        print(
            "Round-trip successful:",
            text == decoded
        )


if __name__ == "__main__":
    main()