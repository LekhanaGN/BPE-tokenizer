from tokenizer import BasicTokenizer


def main():

    tokenizer = BasicTokenizer()

    tokenizer.load("models/basic.model.json")

    test_texts = [
        "aaabdaaabac",
        "aaabac",
        "aaabaaab",
        "hello world",
        "Hello 😊",
        "ಕನ್ನಡ",
        "नमस्ते",
        ""
    ]

    print("\n--- Tokenizer Testing ---")

    for text in test_texts:

        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded)

        print("\nOriginal text:", repr(text))
        print("Encoded tokens:", encoded)
        print("Decoded text:", repr(decoded))
        print("Original bytes:", len(text.encode("utf-8")))
        print("Token count:", len(encoded))

        if encoded:
            ratio = len(text.encode("utf-8")) / len(encoded)
            print("Compression ratio:", round(ratio, 2))

        print("Round-trip successful:", text == decoded)


if __name__ == "__main__":
    main()