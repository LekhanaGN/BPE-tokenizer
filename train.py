from tokenizer import BasicTokenizer, RegexTokenizer


def main():

    text = (
        "hello123!!! hello123!!! "
        "hello world hello world "
        "Python is fun. Python is fun. "
        "AI and machine learning. "
        "Hello 😊 Hello 😊 "
        "ಕನ್ನಡ ಕನ್ನಡ नमस्ते नमस्ते"
    )

    vocab_size = 300

    print("\n--- Basic Tokenizer Training ---\n")

    basic = BasicTokenizer()

    basic.train(
        text,
        vocab_size=vocab_size,
        verbose=False
    )

    basic.save("models/basic")

    print("\n--- Regex Tokenizer Training ---\n")

    regex_tokenizer = RegexTokenizer()

    print("Regex chunks:")
    print(regex_tokenizer.split_text(text))
    print()

    regex_tokenizer.train(
        text,
        vocab_size=vocab_size,
        verbose=False
    )

    regex_tokenizer.save("models/regex")


if __name__ == "__main__":
    main()