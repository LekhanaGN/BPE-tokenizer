from tokenizer import RegexTokenizer


def display_results(tokenizer, text, allowed_special):

    print("\nInput:", repr(text))
    print("Allowed special:", allowed_special)

    try:

        tokens = tokenizer.encode(
            text,
            allowed_special=allowed_special
        )

        print("Encoded tokens:", tokens)

        print("Token representations:", [
            tokenizer.vocab[token]
            for token in tokens
        ])

        decoded = tokenizer.decode(tokens)

        print("Decoded text:", repr(decoded))

        print(
            "Without special tokens:",
            repr(
                tokenizer.decode(
                    tokens,
                    skip_special=True
                )
            )
        )

        print("Token count:", len(tokens))
        print("Round-trip successful:", decoded == text)

    except ValueError as error:

        print("Error:", error)


def main():

    tokenizer = RegexTokenizer()

    tokenizer.load("models/regex.model.json")

    print("\nRegistered special tokens:")

    for token, token_id in tokenizer.special_tokens.items():

        print(token, "->", token_id)

    text = "<|bos|>hello world<|eos|>"

    print("\n--- Test 1: Allow all special tokens ---")

    display_results(tokenizer, text, "all")

    print("\n--- Test 2: Treat as ordinary text ---")

    display_results(tokenizer, text, "none")

    print("\n--- Test 3: Reject special tokens ---")

    display_results(tokenizer, text, "none_raise")

    print("\n--- Test 4: Allow selected special tokens ---")

    display_results(
        tokenizer,
        text,
        {"<|bos|>"}
    )

    print("\n--- Test 5: Conversation tokenization ---")

    conversation = (
        "<|system|>You are a helpful assistant."
        "<|user|>What is BPE?"
        "<|assistant|>BPE stands for Byte Pair Encoding."
        "<|endoftext|>"
    )

    display_results(tokenizer, conversation, "all")

    print("\n--- Test 6: Multilingual text ---")

    display_results(
        tokenizer,
        "<|bos|>Hello 😊 ಕನ್ನಡ नमस्ते<|eos|>",
        "all"
    )

    print("\n--- Test 7: Empty text ---")

    display_results(tokenizer, "", "all")


if __name__ == "__main__":
    main()