from tokenizer import BasicTokenizer, RegexTokenizer


def display_results(tokenizer, text):

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    original_bytes = len(text.encode("utf-8"))

    print("Encoded tokens:", encoded)

    print("Token representations:", [
        tokenizer.vocab[token]
        for token in encoded
    ])

    print("Decoded text:", repr(decoded))
    print("Original bytes:", original_bytes)
    print("Token count:", len(encoded))

    if encoded:

        ratio = original_bytes / len(encoded)

        print("Compression ratio:", round(ratio, 2))

    print("Round-trip successful:", text == decoded)


def main():

    basic = BasicTokenizer()
    basic.load("models/basic.model.json")

    regex_tokenizer = RegexTokenizer()
    regex_tokenizer.load("models/regex.model.json")

    test_texts = [
        "hello123!!!",
        "hello world",
        "Python is fun.",
        "Hello 😊",
        "ಕನ್ನಡ",
        "नमस्ते",
        "AI123!!!",
        "I'm learning BPE.",
        "hello\nworld",
        ""
    ]

    for text in test_texts:

        print("\n" + "=" * 50)
        print("Input text:", repr(text))
        print("=" * 50)

        print("\n--- BasicTokenizer ---")

        display_results(basic, text)

        print("\n--- RegexTokenizer ---")

        print(
            "Regex chunks:",
            regex_tokenizer.split_text(text)
        )

        display_results(regex_tokenizer, text)


if __name__ == "__main__":
    main()