import json
from pathlib import Path
from abc import ABC, abstractmethod


class Tokenizer(ABC):

    def __init__(self):
        self.merges = {}
        self.pattern = None
        self.special_tokens = {}
        self.inverse_special_tokens = {}
        self.vocab = self.build_vocab()

    @abstractmethod
    def train(self, text, vocab_size, verbose=False):
        pass

    @abstractmethod
    def encode(self, text):
        pass

    def decode(self, tokens):

        data = b"".join(
            self.vocab[token_id] for token_id in tokens
        )

        return data.decode("utf-8", errors="replace")

    def build_vocab(self):

        vocab = {i: bytes([i]) for i in range(256)}

        for pair, new_id in sorted(
            self.merges.items(),
            key=lambda item: item[1]
        ):

            vocab[new_id] = (
                vocab[pair[0]] + vocab[pair[1]]
            )

        for token, token_id in self.special_tokens.items():

            vocab[token_id] = token.encode("utf-8")

        return vocab

    def register_special_tokens(self, special_tokens):

        used_ids = set(range(256))
        used_ids.update(self.merges.values())

        registered = {}

        for token, token_id in special_tokens.items():

            if not isinstance(token, str) or not token:
                raise ValueError(
                    "Special token must be a non-empty string"
                )

            if type(token_id) is not int or token_id < 256:
                raise ValueError(
                    "Special token ID must be an integer >= 256"
                )

            if token_id in used_ids:
                raise ValueError(
                    f"Token ID {token_id} is already in use"
                )

            registered[token] = token_id
            used_ids.add(token_id)

        self.special_tokens = registered

        self.inverse_special_tokens = {
            token_id: token
            for token, token_id in registered.items()
        }

        self.vocab = self.build_vocab()

    def save(self, file_prefix):

        prefix = Path(file_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)

        model_path = Path(f"{prefix}.model.json")
        vocab_path = Path(f"{prefix}.vocab.txt")

        model = {
            "version": 1,
            "tokenizer_type": type(self).__name__,
            "vocab_size": len(self.vocab),
            "pattern": self.pattern,
            "special_tokens": self.special_tokens,
            "merges": [
                {
                    "pair": list(pair),
                    "id": new_id
                }
                for pair, new_id in self.merges.items()
            ]
        }

        with open(model_path, "w", encoding="utf-8") as f:

            json.dump(
                model,
                f,
                indent=4,
                ensure_ascii=False
            )

        reverse_merges = {
            new_id: pair
            for pair, new_id in self.merges.items()
        }

        with open(vocab_path, "w", encoding="utf-8") as f:

            for token_id, token_bytes in sorted(
                self.vocab.items()
            ):

                token_text = token_bytes.decode(
                    "utf-8",
                    errors="replace"
                )

                if token_id in self.inverse_special_tokens:

                    f.write(
                        f"{token_id}: {token_text!r} "
                        f"[SPECIAL]\n"
                    )

                elif token_id in reverse_merges:

                    pair = reverse_merges[token_id]

                    f.write(
                        f"{token_id}: {token_text!r} "
                        f"{token_bytes!r} <- {pair}\n"
                    )

                else:

                    f.write(
                        f"{token_id}: {token_text!r} "
                        f"{token_bytes!r}\n"
                    )

        print("Model saved to:", model_path)
        print("Vocabulary saved to:", vocab_path)

    def load(self, model_path):

        with open(model_path, "r", encoding="utf-8") as f:

            model = json.load(f)

        if model["version"] != 1:
            raise ValueError("Unsupported model version")

        if model["tokenizer_type"] != type(self).__name__:
            raise ValueError("Incorrect tokenizer type")

        self.pattern = model.get("pattern")

        self.merges = {
            tuple(item["pair"]): item["id"]
            for item in model["merges"]
        }

        self.register_special_tokens(
            model.get("special_tokens", {})
        )

        if len(self.vocab) != model["vocab_size"]:
            raise ValueError("Vocabulary size mismatch")

        print("Model loaded from:", model_path)
        print("Vocabulary size:", len(self.vocab))
        print("Learned merges:", len(self.merges))
        print("Special tokens:", len(self.special_tokens))