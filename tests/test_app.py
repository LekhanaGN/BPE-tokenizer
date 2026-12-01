import pytest

from tokenizer import (
    BasicTokenizer,
    RegexTokenizer,
    IndicTokenizer
)

from app_utils import (
    encode_text,
    calculate_metrics,
    describe_token,
    describe_tokens,
    get_vocab_size,
    get_token_bytes,
    iter_vocabulary
)


@pytest.fixture(params=[
    BasicTokenizer,
    RegexTokenizer,
    IndicTokenizer
])
def tokenizer(request):

    instance = request.param()

    corpus = (
        "hello world hello world "
        "Python Python "
        "ಕನ್ನಡ ಕನ್ನಡ ಕನ್ನಡ "
        "नमस्ते नमस्ते नमस्ते "
        "Hello 😊 Hello 😊"
    )

    instance.train(
        corpus,
        vocab_size=300
    )

    return instance


@pytest.mark.parametrize("text", [
    "Hello world",
    "ಕನ್ನಡ",
    "नमस्ते",
    "Hello ಕನ್ನಡ नमस्ते 😊",
    "123456789",
    "hello\nworld\tPython",
    "   ",
    ""
])
def test_application_round_trip(tokenizer, text):

    metrics = calculate_metrics(
        tokenizer,
        text
    )

    assert metrics["round_trip"]

    assert metrics["decoded"] == text


def test_byte_count(tokenizer):

    text = "ಕನ್ನಡ"

    metrics = calculate_metrics(
        tokenizer,
        text
    )

    assert metrics["byte_count"] == 15

    assert metrics["character_count"] == 5


def test_token_count(tokenizer):

    metrics = calculate_metrics(
        tokenizer,
        "hello world"
    )

    assert metrics["token_count"] == len(
        metrics["tokens"]
    )


def test_compression_ratio(tokenizer):

    metrics = calculate_metrics(
        tokenizer,
        "hello world"
    )

    expected = (
        metrics["byte_count"]
        / metrics["token_count"]
    )

    assert metrics["compression_ratio"] == (
        pytest.approx(expected)
    )


def test_empty_metrics(tokenizer):

    metrics = calculate_metrics(
        tokenizer,
        ""
    )

    assert metrics["token_count"] == 0

    assert metrics["compression_ratio"] == 0

    assert metrics["fertility"] == 0

    assert metrics["reduction"] == 0


def test_encoding_time(tokenizer):

    metrics = calculate_metrics(
        tokenizer,
        "hello"
    )

    assert metrics["encoding_time_ms"] >= 0

    assert metrics["decoding_time_ms"] >= 0


def test_describe_token(tokenizer):

    details = describe_token(
        tokenizer,
        97
    )

    assert details["Token ID"] == 97

    assert details["Text"] == "a"

    assert details["Bytes"] == "[97]"

    assert details["Hex"] == "61"

    assert details["Byte count"] == 1


def test_describe_multiple_tokens(tokenizer):

    tokens = [97, 98, 99]

    details = describe_tokens(
        tokenizer,
        tokens
    )

    assert len(details) == 3

    assert details[0]["Text"] == "a"

    assert details[1]["Text"] == "b"

    assert details[2]["Text"] == "c"


def test_vocab_size(tokenizer):

    assert get_vocab_size(tokenizer) == len(
        tokenizer.vocab
    )


def test_token_bytes(tokenizer):

    assert get_token_bytes(
        tokenizer,
        97
    ) == b"a"


def test_vocabulary_iteration(tokenizer):

    entries = dict(
        iter_vocabulary(tokenizer)
    )

    assert entries == tokenizer.vocab


def test_encoding_preserves_model(tokenizer):

    original_vocab = tokenizer.vocab.copy()

    original_merges = tokenizer.merges.copy()

    encode_text(
        tokenizer,
        "Hello ಕನ್ನಡ नमस्ते"
    )

    assert tokenizer.vocab == original_vocab

    assert tokenizer.merges == original_merges


def test_special_tokens_as_ordinary():

    tokenizer = IndicTokenizer()

    tokenizer.register_special_tokens({
        "<|bos|>": 300
    })

    tokens = encode_text(
        tokenizer,
        "<|bos|>hello"
    )

    assert 300 not in tokens

    assert tokenizer.decode(tokens) == (
        "<|bos|>hello"
    )