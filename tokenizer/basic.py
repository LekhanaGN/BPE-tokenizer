from .utils import get_stats, merge


class BasicTokenizer:

    def __init__(self):
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

    def train(self, text, vocab_size, verbose=False):

        if vocab_size < 256:
            raise ValueError("Vocabulary size must be at least 256")

        num_merges = vocab_size - 256

        tokens = list(text.encode("utf-8"))
        original_count = len(tokens)

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        for i in range(num_merges):

            stats = get_stats(tokens)

            if not stats:
                break

            pair = max(stats, key=stats.get)

            new_id = 256 + i

            tokens = merge(tokens, pair, new_id)

            self.merges[pair] = new_id

            self.vocab[new_id] = (
                self.vocab[pair[0]] +
                self.vocab[pair[1]]
            )

            if verbose:
                print(f"Merge {i + 1}/{num_merges}")
                print(f"Pair: {pair} -> {new_id}")
                print(f"New token: {self.vocab[new_id]}")
                print(f"Frequency: {stats[pair]}")
                print(f"Tokens: {tokens}")
                print()

        print("Training completed!")
        print("Original token count:", original_count)
        print("Final token count:", len(tokens))
        print("Vocabulary size:", len(self.vocab))

        if tokens:
            ratio = original_count / len(tokens)
            print("Compression ratio:", round(ratio, 2))

        return tokens

    def encode(self, text):

        tokens = list(text.encode("utf-8"))

        while len(tokens) >= 2:

            stats = get_stats(tokens)

            pair = min(
                stats,
                key=lambda p: self.merges.get(p, float("inf"))
            )

            if pair not in self.merges:
                break

            new_id = self.merges[pair]

            tokens = merge(tokens, pair, new_id)

        return tokens

    def decode(self, tokens):

        data = b"".join(
            self.vocab[token_id] for token_id in tokens
        )

        return data.decode("utf-8", errors="replace")