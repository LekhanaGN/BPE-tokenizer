import json

from pathlib import Path

from .utils import get_stats, merge


class BPEVisualizer:

    def __init__(self, tokenizer):

        self.tokenizer = tokenizer

    def describe_token(self, token_id):

        token_bytes = self.tokenizer.vocab[token_id]

        return {
            "id": token_id,

            "text": token_bytes.decode(
                "utf-8",
                errors="replace"
            ),

            "bytes": list(token_bytes),

            "hex": token_bytes.hex(" "),

            "byte_count": len(token_bytes),

            "is_special": (
                token_id in
                self.tokenizer.inverse_special_tokens
            )
        }

    def describe_tokens(self, tokens):

        return [
            self.describe_token(token)
            for token in tokens
        ]

    def get_chunks(self, text):

        if hasattr(self.tokenizer, "split_text"):

            return self.tokenizer.split_text(text)

        return [text] if text else []

    def describe_pairs(self, stats):

        pairs = []

        for pair, frequency in stats.items():

            merge_id = self.tokenizer.merges.get(pair)

            pairs.append({
                "pair": list(pair),

                "left": self.describe_token(pair[0]),

                "right": self.describe_token(pair[1]),

                "frequency": frequency,

                "learned_merge": merge_id is not None,

                "merge_id": merge_id
            })

        pairs.sort(
            key=lambda item: (
                -item["frequency"],
                item["pair"]
            )
        )

        return pairs

    def trace_chunk(self, chunk, chunk_index):

        tokens = list(chunk.encode("utf-8"))

        initial_tokens = tokens.copy()

        steps = []

        iteration = 0

        while len(tokens) >= 2:

            stats = get_stats(tokens)

            pair = min(
                stats,
                key=lambda p: self.tokenizer.merges.get(
                    p,
                    float("inf")
                )
            )

            if pair not in self.tokenizer.merges:
                break

            new_id = self.tokenizer.merges[pair]

            before = tokens.copy()

            tokens = merge(
                tokens,
                pair,
                new_id
            )

            iteration += 1

            steps.append({
                "iteration": iteration,

                "chunk_index": chunk_index,

                "tokens_before": before,

                "tokens_after": tokens.copy(),

                "pair_frequencies": self.describe_pairs(
                    stats
                ),

                "selected_pair": list(pair),

                "selected_pair_frequency": stats[pair],

                "new_token": self.describe_token(
                    new_id
                ),

                "token_count_before": len(before),

                "token_count_after": len(tokens),

                "tokens_removed": (
                    len(before) - len(tokens)
                )
            })

        return {
            "chunk_index": chunk_index,

            "text": chunk,

            "initial_tokens": initial_tokens,

            "initial_token_details":
                self.describe_tokens(initial_tokens),

            "steps": steps,

            "final_tokens": tokens,

            "final_token_details":
                self.describe_tokens(tokens),

            "total_iterations": len(steps)
        }

    def trace(self, text):

        chunks = self.get_chunks(text)

        chunk_results = []

        final_tokens = []

        total_iterations = 0

        for index, chunk in enumerate(chunks):

            result = self.trace_chunk(
                chunk,
                index
            )

            chunk_results.append(result)

            final_tokens.extend(
                result["final_tokens"]
            )

            total_iterations += result[
                "total_iterations"
            ]

        original_bytes = len(
            text.encode("utf-8")
        )

        final_count = len(final_tokens)

        decoded = self.tokenizer.decode(
            final_tokens
        )

        compression_ratio = (
            original_bytes / final_count
            if final_count else 0
        )

        reduction = (
            (original_bytes - final_count)
            / original_bytes * 100
            if original_bytes else 0
        )

        if hasattr(
            self.tokenizer,
            "encode_ordinary"
        ):

            actual_tokens = (
                self.tokenizer.encode_ordinary(text)
            )

        else:

            actual_tokens = (
                self.tokenizer.encode(text)
            )

        return {
            "tokenizer":
                type(self.tokenizer).__name__,

            "input_text": text,

            "original_bytes": original_bytes,

            "utf8_bytes": list(
                text.encode("utf-8")
            ),

            "character_count": len(text),

            "vocabulary_size": len(
                self.tokenizer.vocab
            ),

            "chunks": chunk_results,

            "chunk_count": len(chunks),

            "total_iterations": total_iterations,

            "final_tokens": final_tokens,

            "final_token_details":
                self.describe_tokens(final_tokens),

            "final_token_count": final_count,

            "compression_ratio": round(
                compression_ratio, 4
            ),

            "token_reduction_percent": round(
                reduction, 4
            ),

            "decoded_text": decoded,

            "round_trip_success": decoded == text,

            "matches_actual_encoding":
                final_tokens == actual_tokens
        }

    def export_json(self, trace, output_path):

        path = Path(output_path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                trace,
                file,
                indent=4,
                ensure_ascii=False
            )

        return path