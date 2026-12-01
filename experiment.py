from tokenizer.utils import get_stats


def text_to_bytes(text):
    return list(text.encode("utf-8"))


def bytes_to_text(tokens):
    return bytes(tokens).decode("utf-8")


text = "aaabdaaabac"

tokens = text_to_bytes(text)
print("Original text:", text)
print("Tokens:", tokens)

stats = get_stats(tokens)
print("\nPair frequencies:")

for pair, count in stats.items():
    print(pair, ":", count)

if stats:
    most_frequent = max(stats, key=stats.get)

    print("\nMost frequent pair:", most_frequent)
    print("Frequency:", stats[most_frequent])

print("\nDecoded text:", bytes_to_text(tokens))