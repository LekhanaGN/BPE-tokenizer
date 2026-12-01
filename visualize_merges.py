import argparse

from pathlib import Path

from tokenizer import (
    BasicTokenizer,
    RegexTokenizer,
    IndicTokenizer,
    BPEVisualizer
)


TOKENIZERS = {
    "basic": BasicTokenizer,
    "regex": RegexTokenizer,
    "indic": IndicTokenizer
}


def load_tokenizer(name, vocab_size):

    tokenizer = TOKENIZERS[name]()

    model_path = (
        Path("models/multilingual")
        / f"{name}_{vocab_size}.model.json"
    )

    if not model_path.exists():

        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Run train_multilingual.py first."
        )

    tokenizer.load(model_path)

    return tokenizer


def print_token_details(details):

    print(
        f"{'ID':<8}"
        f"{'Text':<25}"
        f"{'Bytes'}"
    )

    print("-" * 65)

    for token in details:

        print(
            f"{token['id']:<8}"
            f"{repr(token['text']):<25}"
            f"{token['bytes']}"
        )


def print_chunk(chunk, show_pairs=False):

    print("\n" + "=" * 70)

    print(
        "CHUNK",
        chunk["chunk_index"] + 1
    )

    print("=" * 70)

    print("Text:", repr(chunk["text"]))

    print(
        "Initial tokens:",
        chunk["initial_tokens"]
    )

    if not chunk["steps"]:

        print("No learned merges applicable.")

    for step in chunk["steps"]:

        print("\n" + "-" * 50)

        print(
            "Iteration:",
            step["iteration"]
        )

        print(
            "Before:",
            step["tokens_before"]
        )

        if show_pairs:

            print("\nAdjacent pair frequencies:")

            for pair in step["pair_frequencies"]:

                print(
                    pair["pair"],
                    "Frequency:",
                    pair["frequency"],
                    "Merge ID:",
                    pair["merge_id"]
                )

        print(
            "Selected pair:",
            step["selected_pair"]
        )

        print(
            "Pair frequency:",
            step["selected_pair_frequency"]
        )

        new_token = step["new_token"]

        print(
            "New token ID:",
            new_token["id"]
        )

        print(
            "New token text:",
            repr(new_token["text"])
        )

        print(
            "New token bytes:",
            new_token["bytes"]
        )

        print(
            "After:",
            step["tokens_after"]
        )

        print(
            "Tokens removed:",
            step["tokens_removed"]
        )

    print("\nFinal chunk tokens:")

    print(chunk["final_tokens"])


def print_trace(trace, show_pairs=False):

    print("\n" + "=" * 70)

    print("BPE MERGE VISUALIZATION")

    print("=" * 70)

    print("Tokenizer:", trace["tokenizer"])

    print("Input:", repr(trace["input_text"]))

    print(
        "Vocabulary size:",
        trace["vocabulary_size"]
    )

    print(
        "Original UTF-8 bytes:",
        trace["utf8_bytes"]
    )

    print(
        "Original byte count:",
        trace["original_bytes"]
    )

    print(
        "Number of chunks:",
        trace["chunk_count"]
    )

    print("\nRegex chunks:")

    for chunk in trace["chunks"]:

        print(
            chunk["chunk_index"] + 1,
            repr(chunk["text"])
        )

    for chunk in trace["chunks"]:

        print_chunk(
            chunk,
            show_pairs
        )

    print("\n" + "=" * 70)

    print("FINAL TOKEN REPRESENTATIONS")

    print("=" * 70)

    print_token_details(
        trace["final_token_details"]
    )

    print("\nFinal tokens:", trace["final_tokens"])

    print(
        "Final token count:",
        trace["final_token_count"]
    )

    print(
        "Total merge iterations:",
        trace["total_iterations"]
    )

    print(
        "Compression ratio:",
        trace["compression_ratio"]
    )

    print(
        "Token reduction:",
        trace["token_reduction_percent"],
        "%"
    )

    print(
        "Decoded text:",
        repr(trace["decoded_text"])
    )

    print(
        "Round-trip successful:",
        trace["round_trip_success"]
    )

    print(
        "Matches actual encoding:",
        trace["matches_actual_encoding"]
    )


def print_comparison(traces):

    print("\n" + "=" * 80)

    print("TOKENIZER COMPARISON")

    print("=" * 80)

    print(
        f"{'Tokenizer':<20}"
        f"{'Chunks':<10}"
        f"{'Bytes':<10}"
        f"{'Tokens':<10}"
        f"{'Ratio':<10}"
        f"{'Correct'}"
    )

    print("-" * 80)

    for trace in traces:

        print(
            f"{trace['tokenizer']:<20}"
            f"{trace['chunk_count']:<10}"
            f"{trace['original_bytes']:<10}"
            f"{trace['final_token_count']:<10}"
            f"{trace['compression_ratio']:<10.2f}"
            f"{trace['round_trip_success']}"
        )


def main():

    parser = argparse.ArgumentParser(
        description="BPE merge visualization tool"
    )

    parser.add_argument(
        "--tokenizer",
        choices=[
            "basic",
            "regex",
            "indic",
            "all"
        ],
        default="indic"
    )

    parser.add_argument(
        "--vocab",
        type=int,
        default=2048
    )

    parser.add_argument(
        "--text",
        type=str,
        default=None
    )

    parser.add_argument(
        "--show-pairs",
        action="store_true"
    )

    args = parser.parse_args()

    text = args.text

    if text is None:

        text = input("Enter text: ")

    if args.tokenizer == "all":

        names = list(TOKENIZERS.keys())

    else:

        names = [args.tokenizer]

    traces = []

    for name in names:

        tokenizer = load_tokenizer(
            name,
            args.vocab
        )

        visualizer = BPEVisualizer(
            tokenizer
        )

        trace = visualizer.trace(text)

        print_trace(
            trace,
            args.show_pairs
        )

        output_path = (
            f"results/merge_trace_{name}.json"
        )

        visualizer.export_json(
            trace,
            output_path
        )

        print("\nTrace saved:", output_path)

        traces.append(trace)

    if len(traces) > 1:

        print_comparison(traces)


if __name__ == "__main__":
    main()