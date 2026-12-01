import pytest

from tokenizer import RegexTokenizer


@pytest.fixture
def tokenizer():

    tokenizer = RegexTokenizer()

    text = (
        "hello123!!! hello123!!! "
        "hello world hello world "
        "Python is fun. Python is fun. "
        "ಕನ್ನಡ ಕನ್ನಡ नमस्ते नमस्ते "
        "Hello 😊 Hello 😊"
    )

    tokenizer.train(text, vocab_size=300)

    return tokenizer


def test_split_letters_numbers():

    tokenizer = RegexTokenizer()

    assert tokenizer.split_text(
        "hello123!!!"
    ) == [
        "hello",
        "123",
        "!!!"
    ]


def test_split_spaces():

    tokenizer = RegexTokenizer()

    assert tokenizer.split_text(
        "hello world"
    ) == [
        "hello",
        " world"
    ]


def test_number_grouping():

    tokenizer = RegexTokenizer()

    assert tokenizer.split_text(
        "123456789"
    ) == [
        "123",
        "456",
        "789"
    ]


def test_contractions():

    tokenizer = RegexTokenizer()

    assert tokenizer.split_text(
        "I'm learning"
    ) == [
        "I",
        "'m",
        " learning"
    ]


def test_no_cross_chunk_merges():

    tokenizer = RegexTokenizer()

    tokenizer.train(
        "ab12 ab12 ab12",
        vocab_size=300
    )

    assert (98, 49) not in tokenizer.merges

    assert b"ab12" not in tokenizer.vocab.values()


@pytest.mark.parametrize("text", [
    "hello123!!!",
    "hello world",
    "I'm learning BPE.",
    "ಕನ್ನಡ",
    "नमस्ते",
    "你好",
    "مرحبا",
    "😊🚀🔥",
    "hello\nworld",
    "   ",
    "",
    "Python123!@#"
])
def test_round_trip(tokenizer, text):

    assert tokenizer.decode(
        tokenizer.encode(text)
    ) == text


def test_empty_encoding(tokenizer):

    assert tokenizer.encode("") == []


def test_invalid_vocab_size():

    tokenizer = RegexTokenizer()

    with pytest.raises(ValueError):

        tokenizer.train("hello", 255)


def test_invalid_pattern_coverage():

    tokenizer = RegexTokenizer(
        pattern=r"\p{L}+"
    )

    with pytest.raises(ValueError):

        tokenizer.encode("hello123")