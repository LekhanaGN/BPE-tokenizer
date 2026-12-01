import regex

from .base import Tokenizer
from .utils import get_stats, merge


GPT4_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?+\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]++[\r\n]*"
    r"|\s*[\r\n]"
    r"|\s+(?!\S)"
    r"|\s+"
)


class RegexTokenizer(Tokenizer):

    def __init__(self, pattern=None):

        super().__init__()

        self.pattern = (
            GPT4_PATTERN if pattern is None else pattern
        )

        self.compiled_pattern = regex.compile(self.pattern)

    def split_text(self, text):

        chunks = [
            match.group(0)
            for match in self.compiled_pattern.finditer(text)
        ]

        if "".join(chunks) != text:

            raise ValueError(
                "Regex pattern does not cover the entire text"
            )

        return chunks

    def train(self, text, vocab_size, verbose=False):

        if vocab_size < 256:

            raise ValueError(
                "Vocabulary size must be at least 256"
            )

        num_merges = vocab_size - 256

        chunks = self.split_text(text)

        token_chunks = [
            list(chunk.encode("utf-8"))
            for chunk in chunks
        ]

        original_count = sum(
            len(chunk) for chunk in token_chunks
        )

        self.merges = {}
        self.special_tokens = {}
        self.inverse_special_tokens = {}
        self.vocab = self.build_vocab()

        for i in range(num_merges):

            stats = {}

            for chunk in token_chunks:
                get_stats(chunk, stats)

            if not stats:
                break

            pair = max(stats, key=stats.get)

            new_id = 256 + i

            token_chunks = [
                merge(chunk, pair, new_id)
                for chunk in token_chunks
            ]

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
                print()

        final_tokens = [
            token
            for chunk in token_chunks
            for token in chunk
        ]

        print("Training completed!")
        print("Number of chunks:", len(chunks))
        print("Original token count:", original_count)
        print("Final token count:", len(final_tokens))
        print("Vocabulary size:", len(self.vocab))

        if final_tokens:

            ratio = original_count / len(final_tokens)

            print("Compression ratio:", round(ratio, 2))

        return final_tokens

    def _encode_chunk(self, chunk):

        tokens = list(chunk.encode("utf-8"))

        while len(tokens) >= 2:

            stats = get_stats(tokens)

            pair = min(
                stats,
                key=lambda p: self.merges.get(
                    p, float("inf")
                )
            )

            if pair not in self.merges:
                break

            new_id = self.merges[pair]

            tokens = merge(tokens, pair, new_id)

        return tokens

    def encode_ordinary(self, text):

        chunks = self.split_text(text)

        tokens = []

        for chunk in chunks:

            chunk_tokens = self._encode_chunk(chunk)

            tokens.extend(chunk_tokens)

        return tokens

    def encode(self, text, allowed_special="none_raise"):

        special = {}

        if allowed_special == "all":

            special = self.special_tokens

        elif allowed_special == "none":

            special = {}

        elif allowed_special == "none_raise":

            for token in self.special_tokens:

                if token in text:

                    raise ValueError(
                        f"Disallowed special token: {token}"
                    )

        elif isinstance(allowed_special, (set, frozenset)):

            unknown = (
                allowed_special - self.special_tokens.keys()
            )

            if unknown:

                raise ValueError(
                    f"Unknown special tokens: {unknown}"
                )

            special = {
                token: token_id
                for token, token_id in self.special_tokens.items()
                if token in allowed_special
            }

        else:

            raise ValueError(
                "Invalid allowed_special argument"
            )

        if not special:

            return self.encode_ordinary(text)

        ordered_special = sorted(
            special,
            key=len,
            reverse=True
        )

        special_pattern = (
            "("
            + "|".join(
                regex.escape(token)
                for token in ordered_special
            )
            + ")"
        )

        parts = regex.split(special_pattern, text)

        tokens = []

        for part in parts:

            if part in special:

                tokens.append(special[part])

            else:

                tokens.extend(
                    self.encode_ordinary(part)
                )

        return tokens

    def decode(self, tokens, skip_special=False):

        byte_parts = []

        for token_id in tokens:

            if (
                skip_special
                and token_id in self.inverse_special_tokens
            ):
                continue

            if token_id not in self.vocab:

                raise ValueError(
                    f"Unknown token ID: {token_id}"
                )

            byte_parts.append(self.vocab[token_id])

        data = b"".join(byte_parts)

        return data.decode("utf-8", errors="replace")

    def load(self, model_path):

        super().load(model_path)

        if self.pattern is None:

            raise ValueError(
                "Regex pattern missing from model"
            )

        self.compiled_pattern = regex.compile(self.pattern)