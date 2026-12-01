import pytest

from tokenizer import BasicTokenizer


@pytest.fixture
def tokenizer():

    tokenizer = BasicTokenizer()

    tokenizer.train(
        "aaabdaaabac",
        vocab_size=259
    )

    return tokenizer


def test_initial_vocabulary():

    tokenizer = BasicTokenizer()

    assert len(tokenizer.vocab) == 256


def test_training(tokenizer):

    assert len(tokenizer.vocab) == 259

    assert len(tokenizer.merges) == 3


def test_learned_merges(tokenizer):

    assert tokenizer.merges == {
        (97, 97): 256,
        (256, 97): 257,
        (257, 98): 258
    }


def test_encode(tokenizer):

    assert tokenizer.encode("aaabac") == [
        258, 97, 99
    ]


def test_decode(tokenizer):

    assert tokenizer.decode(
        [258, 97, 99]
    ) == "aaabac"


@pytest.mark.parametrize("text", [
    "hello world",
    "aaabaaab",
    "Hello 😊",
    "ಕನ್ನಡ",
    "नमस्ते",
    "你好",
    "مرحبا",
    "123456789",
    "!@#$%^&*()",
    "hello\nworld\tPython",
    ""
])
def test_round_trip(tokenizer, text):

    encoded = tokenizer.encode(text)

    decoded = tokenizer.decode(encoded)

    assert decoded == text


def test_invalid_vocab_size():

    tokenizer = BasicTokenizer()

    with pytest.raises(ValueError):

        tokenizer.train("hello", 100)


def test_empty_training():

    tokenizer = BasicTokenizer()

    tokenizer.train("", 300)

    assert len(tokenizer.vocab) == 256

    assert tokenizer.merges == {}


def test_early_stopping():

    tokenizer = BasicTokenizer()

    tokenizer.train("aa", 300)

    assert len(tokenizer.vocab) == 257


def test_encoding_does_not_modify_vocab(tokenizer):

    original_vocab = tokenizer.vocab.copy()

    original_merges = tokenizer.merges.copy()

    tokenizer.encode("aaab hello world")

    assert tokenizer.vocab == original_vocab

    assert tokenizer.merges == original_merges