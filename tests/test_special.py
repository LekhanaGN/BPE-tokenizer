import pytest

from tokenizer import RegexTokenizer


@pytest.fixture
def tokenizer():

    tokenizer = RegexTokenizer()

    tokenizer.train(
        "hello world hello world",
        vocab_size=280
    )

    tokenizer.register_special_tokens({
        "<|bos|>": 300,
        "<|eos|>": 301,
        "<|pad|>": 302,
        "<|user|>": 303,
        "<|assistant|>": 304
    })

    return tokenizer


def test_special_registration(tokenizer):

    assert tokenizer.special_tokens[
        "<|bos|>"
    ] == 300

    assert tokenizer.vocab[300] == b"<|bos|>"


def test_allow_all(tokenizer):

    tokens = tokenizer.encode(
        "<|bos|>hello<|eos|>",
        allowed_special="all"
    )

    assert tokens[0] == 300

    assert tokens[-1] == 301


def test_allow_none(tokenizer):

    tokens = tokenizer.encode(
        "<|bos|>hello<|eos|>",
        allowed_special="none"
    )

    assert 300 not in tokens

    assert 301 not in tokens


def test_reject_special(tokenizer):

    with pytest.raises(ValueError):

        tokenizer.encode(
            "<|bos|>hello",
            allowed_special="none_raise"
        )


def test_allow_selected(tokenizer):

    tokens = tokenizer.encode(
        "<|bos|>hello<|eos|>",
        allowed_special={"<|bos|>"}
    )

    assert 300 in tokens

    assert 301 not in tokens


def test_skip_special(tokenizer):

    tokens = tokenizer.encode(
        "<|bos|>hello<|eos|>",
        allowed_special="all"
    )

    assert tokenizer.decode(
        tokens,
        skip_special=True
    ) == "hello"


def test_special_round_trip(tokenizer):

    text = (
        "<|user|>Hello"
        "<|assistant|>Hi!"
    )

    tokens = tokenizer.encode(
        text,
        allowed_special="all"
    )

    assert tokenizer.decode(tokens) == text


def test_byte_id_collision(tokenizer):

    with pytest.raises(ValueError):

        tokenizer.register_special_tokens({
            "<|test|>": 97
        })


def test_duplicate_special_ids(tokenizer):

    with pytest.raises(ValueError):

        tokenizer.register_special_tokens({
            "<|first|>": 400,
            "<|second|>": 400
        })


def test_merge_id_collision(tokenizer):

    merge_id = next(
        iter(tokenizer.merges.values())
    )

    with pytest.raises(ValueError):

        tokenizer.register_special_tokens({
            "<|test|>": merge_id
        })


def test_unknown_special_token(tokenizer):

    with pytest.raises(ValueError):

        tokenizer.encode(
            "hello",
            allowed_special={"<|unknown|>"}
        )


def test_invalid_mode(tokenizer):

    with pytest.raises(ValueError):

        tokenizer.encode(
            "hello",
            allowed_special="invalid"
        )


def test_unknown_token_id(tokenizer):

    with pytest.raises(ValueError):

        tokenizer.decode([999999])


def test_empty_special_token(tokenizer):

    with pytest.raises(ValueError):

        tokenizer.register_special_tokens({
            "": 400
        })