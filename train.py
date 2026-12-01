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
        vocab_size=vocab_size
    )

    basic.save("models/basic")

    print("\n--- Regex Tokenizer Training ---\n")

    tokenizer = RegexTokenizer()

    tokenizer.train(
        text,
        vocab_size=vocab_size
    )

    start_id = max(tokenizer.vocab) + 1

    special_tokens = {
        "<|endoftext|>": start_id,
        "<|pad|>": start_id + 1,
        "<|bos|>": start_id + 2,
        "<|eos|>": start_id + 3,
        "<|user|>": start_id + 4,
        "<|assistant|>": start_id + 5,
        "<|system|>": start_id + 6
    }

    tokenizer.register_special_tokens(special_tokens)

    print("\nRegistered special tokens:")

    for token, token_id in tokenizer.special_tokens.items():

        print(token, "->", token_id)

    print("\nTotal vocabulary size:", len(tokenizer.vocab))

    tokenizer.save("models/regex")


if __name__ == "__main__":
    main()