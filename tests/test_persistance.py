import pytest

from tokenizer import BasicTokenizer, RegexTokenizer


@pytest.mark.parametrize("tokenizer_class", [
    BasicTokenizer,
    RegexTokenizer
])
def test_save_and_load(tmp_path, tokenizer_class):

    original = tokenizer_class()

    original.train(
        "hello world hello world",
        vocab_size=280
    )

    prefix = tmp_path / "test"

    original.save(prefix)

    loaded = tokenizer_class()

    loaded.load(
        tmp_path / "test.model.json"
    )

    assert loaded.vocab == original.vocab

    assert loaded.merges == original.merges

    text = "hello world"

    assert loaded.encode(text) == original.encode(text)

    assert loaded.decode(
        loaded.encode(text)
    ) == text


def test_special_token_persistence(tmp_path):

    original = RegexTokenizer()

    original.train("hello world", 270)

    original.register_special_tokens({
        "<|bos|>": 300,
        "<|eos|>": 301
    })

    original.save(tmp_path / "regex")

    loaded = RegexTokenizer()

    loaded.load(
        tmp_path / "regex.model.json"
    )

    assert loaded.special_tokens == original.special_tokens

    assert loaded.vocab == original.vocab

    text = "<|bos|>hello<|eos|>"

    tokens = loaded.encode(
        text,
        allowed_special="all"
    )

    assert loaded.decode(tokens) == text


def test_regex_pattern_persistence(tmp_path):

    original = RegexTokenizer(
        pattern=r"\p{L}+|\p{N}+|\s+|[^\p{L}\p{N}\s]+"
    )

    original.train("hello123 world", 270)

    original.save(tmp_path / "regex")

    loaded = RegexTokenizer()

    loaded.load(
        tmp_path / "regex.model.json"
    )

    assert loaded.pattern == original.pattern

    assert loaded.split_text(
        "hello123"
    ) == original.split_text("hello123")


def test_wrong_tokenizer_type(tmp_path):

    original = BasicTokenizer()

    original.train("hello", 260)

    original.save(tmp_path / "basic")

    loaded = RegexTokenizer()

    with pytest.raises(ValueError):

        loaded.load(
            tmp_path / "basic.model.json"
        )


def test_missing_model():

    tokenizer = BasicTokenizer()

    with pytest.raises(FileNotFoundError):

        tokenizer.load(
            "nonexistent_model_12345.json"
        )


def test_corrupted_model(tmp_path):

    model_path = tmp_path / "corrupted.json"

    model_path.write_text(
        "invalid JSON",
        encoding="utf-8"
    )

    tokenizer = BasicTokenizer()

    with pytest.raises(ValueError):

        tokenizer.load(model_path)


def test_generated_files(tmp_path):

    tokenizer = BasicTokenizer()

    tokenizer.train("hello world", 265)

    tokenizer.save(tmp_path / "test")

    assert (
        tmp_path / "test.model.json"
    ).exists()

    assert (
        tmp_path / "test.vocab.txt"
    ).exists()