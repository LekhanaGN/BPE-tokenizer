import time
import html
import tiktoken
import streamlit as st

from pathlib import Path

from tokenizer import (
    BasicTokenizer,
    RegexTokenizer,
    IndicTokenizer
)


ROOT = Path(__file__).resolve().parent

MODEL_DIR = ROOT / "models" / "multilingual"

RESULTS_DIR = ROOT / "results"


CUSTOM_TOKENIZERS = {
    "BasicTokenizer": BasicTokenizer,
    "RegexTokenizer": RegexTokenizer,
    "IndicTokenizer": IndicTokenizer
}


MODEL_PREFIXES = {
    "BasicTokenizer": "basic",
    "RegexTokenizer": "regex",
    "IndicTokenizer": "indic"
}


GPT_TOKENIZERS = [
    "cl100k_base",
    "o200k_base"
]


ALL_TOKENIZERS = [
    "BasicTokenizer",
    "RegexTokenizer",
    "IndicTokenizer",
    "cl100k_base",
    "o200k_base"
]


TOKEN_COLORS = [
    "#DBEAFE",
    "#DCFCE7",
    "#FCE7F3",
    "#FEF3C7",
    "#EDE9FE",
    "#CFFAFE",
    "#FFEDD5",
    "#E2E8F0"
]


class GPTAdapter:

    def __init__(self, name):

        self.name = name

        self.encoding = tiktoken.get_encoding(name)

        self.vocab_size = self.encoding.n_vocab

    def encode(self, text):

        return self.encoding.encode_ordinary(text)

    def decode(self, tokens):

        return self.encoding.decode(tokens)

    def token_bytes(self, token_id):

        return self.encoding.decode_single_token_bytes(
            token_id
        )


@st.cache_resource(show_spinner=False)
def load_tokenizer(name, vocab_size=2048):

    if name in GPT_TOKENIZERS:

        return GPTAdapter(name)

    tokenizer_class = CUSTOM_TOKENIZERS[name]

    tokenizer = tokenizer_class()

    prefix = MODEL_PREFIXES[name]

    model_path = (
        MODEL_DIR
        / f"{prefix}_{vocab_size}.model.json"
    )

    if not model_path.exists():

        raise FileNotFoundError(
            f"Model not found: {model_path}. "
            "Run train_multilingual.py first."
        )

    tokenizer.load(model_path)

    return tokenizer


def get_available_sizes(name):

    if name in GPT_TOKENIZERS:

        return []

    prefix = MODEL_PREFIXES[name]

    sizes = []

    for path in MODEL_DIR.glob(
        f"{prefix}_*.model.json"
    ):

        try:

            size = int(
                path.name
                .replace(f"{prefix}_", "")
                .replace(".model.json", "")
            )

            sizes.append(size)

        except ValueError:

            continue

    return sorted(set(sizes))


def encode_text(tokenizer, text):

    if hasattr(tokenizer, "encode_ordinary"):

        return tokenizer.encode_ordinary(text)

    return tokenizer.encode(text)


def get_vocab_size(tokenizer):

    if isinstance(tokenizer, GPTAdapter):

        return tokenizer.vocab_size

    return len(tokenizer.vocab)


def get_token_bytes(tokenizer, token_id):

    if isinstance(tokenizer, GPTAdapter):

        return tokenizer.token_bytes(token_id)

    return tokenizer.vocab[token_id]


def describe_token(tokenizer, token_id):

    raw = get_token_bytes(
        tokenizer,
        token_id
    )

    return {
        "Token ID": token_id,

        "Text": raw.decode(
            "utf-8",
            errors="replace"
        ),

        "Bytes": str(list(raw)),

        "Hex": raw.hex(" "),

        "Byte count": len(raw)
    }


def describe_tokens(tokenizer, tokens):

    return [
        describe_token(tokenizer, token)
        for token in tokens
    ]


def calculate_metrics(tokenizer, text):

    start = time.perf_counter()

    tokens = encode_text(tokenizer, text)

    encoding_time = time.perf_counter() - start

    start = time.perf_counter()

    decoded = tokenizer.decode(tokens)

    decoding_time = time.perf_counter() - start

    byte_count = len(text.encode("utf-8"))

    token_count = len(tokens)

    word_count = len(text.split())

    return {
        "tokens": tokens,

        "decoded": decoded,

        "byte_count": byte_count,

        "character_count": len(text),

        "word_count": word_count,

        "token_count": token_count,

        "compression_ratio": (
            byte_count / token_count
            if token_count else 0
        ),

        "fertility": (
            token_count / word_count
            if word_count else 0
        ),

        "reduction": (
            (byte_count - token_count)
            / byte_count * 100
            if byte_count else 0
        ),

        "encoding_time_ms": (
            encoding_time * 1000
        ),

        "decoding_time_ms": (
            decoding_time * 1000
        ),

        "round_trip": decoded == text
    }


def render_tokens(tokenizer, tokens):

    if not tokens:

        st.info("No tokens to display.")

        return

    blocks = []

    for index, token_id in enumerate(tokens):

        raw = get_token_bytes(
            tokenizer,
            token_id
        )

        try:

            text = raw.decode("utf-8")

        except UnicodeDecodeError:

            text = f"[{raw.hex(' ')}]"

        text = (
            text.replace(" ", "␣")
            .replace("\n", "↵")
            .replace("\t", "⇥")
        )

        safe_text = html.escape(text)

        color = TOKEN_COLORS[
            index % len(TOKEN_COLORS)
        ]

        block = f"""
        <span style="
            display:inline-flex;
            flex-direction:column;
            align-items:center;
            background:{color};
            color:#172033;
            border-radius:7px;
            padding:8px 12px;
            margin:3px;
            font-size:17px;
            overflow-wrap:anywhere;
            max-width:100%;
        ">
            <span>{safe_text}</span>
            <span style="
                font-size:11px;
                color:#475569;
                margin-top:4px;
            ">
                {token_id}
            </span>
        </span>
        """

        blocks.append(block)

    content = (
        '<div style="display:flex;'
        'flex-wrap:wrap;gap:3px;">'
        + "".join(blocks)
        + "</div>"
    )

    st.markdown(
        content,
        unsafe_allow_html=True
    )


def iter_vocabulary(tokenizer):

    if isinstance(tokenizer, GPTAdapter):

        for token_id in range(
            tokenizer.vocab_size
        ):

            try:

                raw = tokenizer.token_bytes(
                    token_id
                )

                yield token_id, raw

            except KeyError:

                continue

    else:

        for token_id, raw in sorted(
            tokenizer.vocab.items()
        ):

            yield token_id, raw