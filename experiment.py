from tokenizer import BasicTokenizer


tokenizer = BasicTokenizer()

training_text = "aaabdaaabac"

print("Training text:", training_text)

tokenizer.train(
    training_text,
    vocab_size=259,
    verbose=True
)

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

print("\n--- Encoding and Decoding Tests ---")

for text in test_texts:

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    original_bytes = len(text.encode("utf-8"))

    print("\nOriginal text:", repr(text))
    print("Encoded tokens:", encoded)
    print("Decoded text:", repr(decoded))
    print("Original byte count:", original_bytes)
    print("Token count:", len(encoded))

    if encoded:
        ratio = original_bytes / len(encoded)
        print("Compression ratio:", round(ratio, 2))

    print("Round-trip successful:", text == decoded)