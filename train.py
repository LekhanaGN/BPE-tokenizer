from tokenizer import BasicTokenizer


def main():

    tokenizer = BasicTokenizer()

    text = "aaabdaaabac"

    print("Starting tokenizer training...\n")

    tokenizer.train(
        text,
        vocab_size=259,
        verbose=True
    )

    print("\nSaving tokenizer...")

    tokenizer.save("models/basic")


if __name__ == "__main__":
    main()