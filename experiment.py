from tokenizer import BasicTokenizer


tokenizer = BasicTokenizer()

text = "aaabdaaabac"

print("Training text:", text)
print()

tokens = tokenizer.train(
    text,
    vocab_size=259,
    verbose=True
)

print("\nLearned merge rules:")

for pair, new_id in tokenizer.merges.items():
    print(pair, "->", new_id)

print("\nLearned vocabulary:")

for token_id, value in tokenizer.vocab.items():
    if token_id >= 256:
        print(token_id, "->", value)

print("\nFinal tokens:", tokens)