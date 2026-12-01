from tokenizer.utils import get_stats, merge


def text_to_bytes(text):
    return list(text.encode("utf-8"))


def bytes_to_text(tokens):
    return bytes(tokens).decode("utf-8")


text = "aaabdaaabac"

tokens = text_to_bytes(text)

print("Original text:", text)
print("Original tokens:", tokens)

stats = get_stats(tokens)

print("\nPair frequencies:")
for pair, count in stats.items():
    print(pair, ":", count)

if stats:
    most_frequent = max(stats, key=stats.get)

    print("\nMost frequent pair:", most_frequent)

    new_id = 256

    merged_tokens = merge(tokens, most_frequent, new_id)

    print("New token ID:", new_id)
    print("Merged tokens:", merged_tokens)

    print("\nOriginal token count:", len(tokens))
    print("Merged token count:", len(merged_tokens))

    compression_ratio = len(tokens) / len(merged_tokens)

    print("Compression ratio:", round(compression_ratio, 2))