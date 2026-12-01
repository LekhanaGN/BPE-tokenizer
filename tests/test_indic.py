import pytest

from tokenizer import IndicTokenizer


@pytest.fixture
def tokenizer():

    tokenizer = IndicTokenizer()

    corpus = (
        "ಕನ್ನಡ ಕನ್ನಡ ಕನ್ನಡ "
        "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ "
        "नमस्ते नमस्ते नमस्ते "
        "कृत्रिम बुद्धिमत्ता "
        "Hello world Hello world "
        "Python123!!!"
    )

    tokenizer.train(
        corpus,
        vocab_size=320
    )

    return tokenizer


def test_initial_vocabulary():

    tokenizer = IndicTokenizer()

    assert len(tokenizer.vocab) == 256


def test_kannada_chunk():

    tokenizer = IndicTokenizer()

    assert tokenizer.split_text(
        "ಕನ್ನಡ"
    ) == ["ಕನ್ನಡ"]


def test_hindi_chunk():

    tokenizer = IndicTokenizer()

    assert tokenizer.split_text(
        "नमस्ते"
    ) == ["नमस्ते"]


def test_kannada_sentence():

    tokenizer = IndicTokenizer()

    assert tokenizer.split_text(
        "ಕನ್ನಡ ಭಾಷೆ"
    ) == [
        "ಕನ್ನಡ",
        " ಭಾಷೆ"
    ]


def test_hindi_sentence():

    tokenizer = IndicTokenizer()

    assert tokenizer.split_text(
        "नमस्ते दुनिया"
    ) == [
        "नमस्ते",
        " दुनिया"
    ]


def test_english_chunks():

    tokenizer = IndicTokenizer()

    assert tokenizer.split_text(
        "hello world"
    ) == [
        "hello",
        " world"
    ]


def test_number_grouping():

    tokenizer = IndicTokenizer()

    assert tokenizer.split_text(
        "123456789"
    ) == [
        "123",
        "456",
        "789"
    ]


def test_mixed_chunks():

    tokenizer = IndicTokenizer()

    assert tokenizer.split_text(
        "hello123!!!"
    ) == [
        "hello",
        "123",
        "!!!"
    ]


def test_zero_width_joiner():

    tokenizer = IndicTokenizer()

    text = "क्\u200dष"

    assert tokenizer.split_text(text) == [text]


def test_zero_width_non_joiner():

    tokenizer = IndicTokenizer()

    text = "क्\u200cष"

    assert tokenizer.split_text(text) == [text]


@pytest.mark.parametrize("text", [
    "ಕನ್ನಡ",
    "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ",
    "ನಮಸ್ಕಾರ",
    "ನಮ್ಮ ಸುಂದರವಾದ ಭಾಷೆ",
    "नमस्ते",
    "कृत्रिम बुद्धिमत्ता",
    "हिंदी भाषा",
    "Hello world",
    "I'm learning BPE.",
    "你好世界",
    "مرحبا بالعالم",
    "😊🚀🔥",
    "Python123!!!",
    "Hello ಕನ್ನಡ नमस्ते",
    "hello\nworld\tPython",
    "क्\u200dष",
    "क्\u200cष",
    "   ",
    ""
])
def test_round_trip(tokenizer, text):

    tokens = tokenizer.encode(text)

    assert tokenizer.decode(tokens) == text


def test_special_tokens(tokenizer):

    start_id = max(tokenizer.vocab) + 1

    tokenizer.register_special_tokens({
        "<|bos|>": start_id,
        "<|eos|>": start_id + 1
    })

    text = "<|bos|>ಕನ್ನಡ<|eos|>"

    tokens = tokenizer.encode(
        text,
        allowed_special="all"
    )

    assert tokens[0] == start_id

    assert tokens[-1] == start_id + 1

    assert tokenizer.decode(tokens) == text

    assert tokenizer.decode(
        tokens,
        skip_special=True
    ) == "ಕನ್ನಡ"


def test_model_persistence(tokenizer, tmp_path):

    tokenizer.save(tmp_path / "indic")

    loaded = IndicTokenizer()

    loaded.load(
        tmp_path / "indic.model.json"
    )

    assert loaded.vocab == tokenizer.vocab

    assert loaded.merges == tokenizer.merges

    assert loaded.pattern == tokenizer.pattern

    text = "ಕನ್ನಡ नमस्ते"

    assert loaded.encode(text) == tokenizer.encode(text)


def test_invalid_vocab_size():

    tokenizer = IndicTokenizer()

    with pytest.raises(ValueError):

        tokenizer.train("ಕನ್ನಡ", 255)


def test_empty_training():

    tokenizer = IndicTokenizer()

    tokenizer.train("", 512)

    assert len(tokenizer.vocab) == 256


def test_complete_text_coverage():

    tokenizer = IndicTokenizer()

    text = "Hello ಕನ್ನಡ नमस्ते 😊 123!\n"

    assert "".join(
        tokenizer.split_text(text)
    ) == text


def test_combining_mark_only():

    tokenizer = IndicTokenizer()

    text = "\u094d"

    assert tokenizer.split_text(text) == [text]

    assert tokenizer.decode(
        tokenizer.encode(text)
    ) == text