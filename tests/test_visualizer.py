import json
import pytest

from tokenizer import (
    BasicTokenizer,
    RegexTokenizer,
    IndicTokenizer,
    BPEVisualizer
)


@pytest.fixture(
    params=[
        BasicTokenizer,
        RegexTokenizer,
        IndicTokenizer
    ]
)
def tokenizer(request):

    instance = request.param()

    corpus = (
        "hello world hello world "
        "aaabdaaabac "
        "ಕನ್ನಡ ಕನ್ನಡ ಕನ್ನಡ "
        "नमस्ते नमस्ते नमस्ते "
        "Python123!!! "
        "Hello 😊 Hello 😊"
    )

    instance.train(
        corpus,
        vocab_size=320
    )

    return instance


@pytest.mark.parametrize("text", [
    "hello world",
    "aaabac",
    "ಕನ್ನಡ",
    "नमस्ते",
    "Hello 😊",
    "Python123!!!",
    "hello\nworld\tPython",
    "Hello ಕನ್ನಡ नमस्ते",
    "   ",
    ""
])
def test_trace_matches_encoding(tokenizer, text):

    visualizer = BPEVisualizer(tokenizer)

    trace = visualizer.trace(text)

    assert trace["final_tokens"] == (
        tokenizer.encode(text)
    )

    assert trace["matches_actual_encoding"]


def test_round_trip(tokenizer):

    visualizer = BPEVisualizer(tokenizer)

    text = "Hello ಕನ್ನಡ नमस्ते 😊"

    trace = visualizer.trace(text)

    assert trace["round_trip_success"]

    assert trace["decoded_text"] == text


def test_original_bytes(tokenizer):

    visualizer = BPEVisualizer(tokenizer)

    trace = visualizer.trace("ಕನ್ನಡ")

    assert trace["original_bytes"] == 15

    assert trace["character_count"] == 5


def test_merge_reduces_token_count(tokenizer):

    visualizer = BPEVisualizer(tokenizer)

    trace = visualizer.trace("hello world")

    for chunk in trace["chunks"]:

        for step in chunk["steps"]:

            assert (
                step["token_count_after"]
                < step["token_count_before"]
            )


def test_token_byte_representation(tokenizer):

    visualizer = BPEVisualizer(tokenizer)

    token = visualizer.describe_token(97)

    assert token["id"] == 97

    assert token["text"] == "a"

    assert token["bytes"] == [97]

    assert token["hex"] == "61"

    assert token["byte_count"] == 1


def test_vocabulary_unchanged(tokenizer):

    visualizer = BPEVisualizer(tokenizer)

    original_vocab = tokenizer.vocab.copy()

    original_merges = tokenizer.merges.copy()

    visualizer.trace(
        "Hello ಕನ್ನಡ नमस्ते"
    )

    assert tokenizer.vocab == original_vocab

    assert tokenizer.merges == original_merges


def test_empty_trace(tokenizer):

    visualizer = BPEVisualizer(tokenizer)

    trace = visualizer.trace("")

    assert trace["final_tokens"] == []

    assert trace["final_token_count"] == 0

    assert trace["total_iterations"] == 0

    assert trace["round_trip_success"]


def test_json_export(tokenizer, tmp_path):

    visualizer = BPEVisualizer(tokenizer)

    trace = visualizer.trace("ಕನ್ನಡ")

    path = visualizer.export_json(
        trace,
        tmp_path / "trace.json"
    )

    assert path.exists()

    loaded = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert loaded == trace


def test_known_merge_sequence():

    tokenizer = BasicTokenizer()

    tokenizer.train(
        "aaabdaaabac",
        vocab_size=259
    )

    visualizer = BPEVisualizer(tokenizer)

    trace = visualizer.trace("aaabac")

    steps = trace["chunks"][0]["steps"]

    assert len(steps) == 3

    assert steps[0]["selected_pair"] == [
        97, 97
    ]

    assert steps[1]["selected_pair"] == [
        256, 97
    ]

    assert steps[2]["selected_pair"] == [
        257, 98
    ]

    assert trace["final_tokens"] == [
        258, 97, 99
    ]


def test_indic_chunk_count():

    tokenizer = IndicTokenizer()

    visualizer = BPEVisualizer(tokenizer)

    trace = visualizer.trace("ಕನ್ನಡ")

    assert trace["chunk_count"] == 1


def test_regex_chunk_count():

    tokenizer = RegexTokenizer()

    visualizer = BPEVisualizer(tokenizer)

    trace = visualizer.trace("ಕನ್ನಡ")

    assert trace["chunk_count"] == 2


def test_special_marker_as_ordinary_text():

    tokenizer = IndicTokenizer()

    tokenizer.register_special_tokens({
        "<|bos|>": 300
    })

    visualizer = BPEVisualizer(tokenizer)

    trace = visualizer.trace(
        "<|bos|>hello"
    )

    assert 300 not in trace["final_tokens"]

    assert trace["round_trip_success"]

    assert trace["matches_actual_encoding"]


def test_encoding_uses_merge_rank():

    tokenizer = BasicTokenizer()

    tokenizer.train(
        "aaabdaaabac",
        vocab_size=259
    )

    visualizer = BPEVisualizer(tokenizer)

    trace = visualizer.trace(
        "aaaaabbbbb"
    )

    first_step = trace["chunks"][0]["steps"][0]

    assert first_step["selected_pair"] == [
        97, 97
    ]