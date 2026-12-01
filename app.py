import json
import pandas as pd
import streamlit as st

from tokenizer import BPEVisualizer

from app_utils import (
    ALL_TOKENIZERS,
    CUSTOM_TOKENIZERS,
    GPT_TOKENIZERS,
    RESULTS_DIR,
    load_tokenizer,
    get_available_sizes,
    get_vocab_size,
    calculate_metrics,
    describe_tokens,
    render_tokens,
    iter_vocabulary
)


st.set_page_config(
    page_title="IndicBPE",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded"
)


SAMPLES = {
    "English": (
        "Artificial intelligence is transforming "
        "the world."
    ),

    "Kannada": (
        "ಕನ್ನಡ ನಮ್ಮ ಸುಂದರವಾದ ಭಾಷೆ."
    ),

    "Hindi": (
        "कृत्रिम बुद्धिमत्ता दुनिया को बदल रही है।"
    ),

    "Mixed": (
        "Hello ಕನ್ನಡ नमस्ते 😊"
    ),

    "Code": (
        "def add(a, b):\n"
        "    return a + b\n"
        "print(add(10, 20))"
    ),

    "Numbers": (
        "1234567890 3.14159 ₹1500 $20"
    )
}


MAX_INPUT_CHARS = 5000

MAX_TRACE_CHARS = 150


def apply_styles():

    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }

        div[data-testid="stMetric"] {
            border: 1px solid rgba(128,128,128,0.25);
            padding: 15px;
            border-radius: 12px;
        }

        .app-subtitle {
            color: #64748B;
            font-size: 17px;
            margin-bottom: 20px;
        }

        </style>
        """,
        unsafe_allow_html=True
    )


def page_header(title, subtitle):

    st.title(title)

    st.caption(subtitle)

    st.divider()


def select_model(
    key,
    custom_only=False
):

    options = (
        list(CUSTOM_TOKENIZERS.keys())
        if custom_only
        else ALL_TOKENIZERS
    )

    col1, col2 = st.columns(2)

    with col1:

        name = st.selectbox(
            "Tokenizer",
            options,
            index=options.index(
                "IndicTokenizer"
            ),
            key=f"{key}_name"
        )

    with col2:

        if name in GPT_TOKENIZERS:

            vocab_size = 0

            st.info("Pretrained vocabulary")

        else:

            sizes = get_available_sizes(name)

            if not sizes:

                st.error(
                    "No trained models found. "
                    "Run train_multilingual.py."
                )

                st.stop()

            vocab_size = st.selectbox(
                "Vocabulary size",
                sizes,
                index=len(sizes) - 1,
                key=f"{key}_vocab"
            )

    try:

        tokenizer = load_tokenizer(
            name,
            vocab_size
        )

    except Exception as error:

        st.error(str(error))

        st.stop()

    return name, vocab_size, tokenizer


def text_input(key, max_chars):

    sample = st.selectbox(
        "Sample input",
        ["Custom"] + list(SAMPLES.keys()),
        key=f"{key}_sample"
    )

    default = (
        SAMPLES[sample]
        if sample != "Custom"
        else ""
    )

    text = st.text_area(
        "Enter text",
        value=default,
        height=160,
        max_chars=max_chars,
        key=f"{key}_text_{sample}"
    )

    st.caption(
        f"{len(text)} / {max_chars} characters"
    )

    return text


def display_metrics(metrics):

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Characters",
        metrics["character_count"]
    )

    col2.metric(
        "UTF-8 bytes",
        metrics["byte_count"]
    )

    col3.metric(
        "Tokens",
        metrics["token_count"]
    )

    col4.metric(
        "Bytes per token",
        f"{metrics['compression_ratio']:.2f}"
    )

    col5, col6, col7, col8 = st.columns(4)

    col5.metric(
        "Token reduction",
        f"{metrics['reduction']:.2f}%"
    )

    col6.metric(
        "Tokens per word",
        f"{metrics['fertility']:.2f}"
    )

    col7.metric(
        "Encoding time",
        f"{metrics['encoding_time_ms']:.3f} ms"
    )

    col8.metric(
        "Decoding time",
        f"{metrics['decoding_time_ms']:.3f} ms"
    )


# ==========================================
# PAGE 1: TOKENIZER PLAYGROUND
# ==========================================

def playground_page():

    page_header(
        "Tokenizer Playground",
        "Explore how multilingual text is "
        "converted into tokens."
    )

    name, vocab_size, tokenizer = select_model(
        "playground"
    )

    text = text_input(
        "playground",
        MAX_INPUT_CHARS
    )

    if not text:

        st.info("Enter text to begin tokenization.")

        return

    metrics = calculate_metrics(
        tokenizer,
        text
    )

    tokens = metrics["tokens"]

    st.subheader("Tokenization metrics")

    display_metrics(metrics)

    st.divider()

    st.subheader("Colored token visualization")

    render_tokens(
        tokenizer,
        tokens
    )

    st.caption(
        "␣ = space, ↵ = newline, ⇥ = tab. "
        "Incomplete UTF-8 tokens are displayed "
        "using hexadecimal bytes."
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Token IDs",
        "Token details",
        "Decoded text",
        "UTF-8 bytes"
    ])

    with tab1:

        st.code(
            str(tokens),
            language="python"
        )

    with tab2:

        details = describe_tokens(
            tokenizer,
            tokens
        )

        st.dataframe(
            pd.DataFrame(details),
            use_container_width=True,
            hide_index=True
        )

    with tab3:

        st.text(metrics["decoded"])

        if metrics["round_trip"]:

            st.success(
                "Round-trip verification successful."
            )

        else:

            st.error(
                "Decoded text differs from input."
            )

    with tab4:

        st.code(
            str(list(text.encode("utf-8"))),
            language="python"
        )

        st.write(
            "Hexadecimal:",
            text.encode("utf-8").hex(" ")
        )

    export = {
        "tokenizer": name,
        "vocabulary_size": get_vocab_size(
            tokenizer
        ),
        "input_text": text,
        "metrics": metrics,
        "token_details": describe_tokens(
            tokenizer,
            tokens
        )
    }

    st.download_button(
        "Download tokenization JSON",
        data=json.dumps(
            export,
            ensure_ascii=False,
            indent=4
        ),
        file_name="tokenization.json",
        mime="application/json"
    )


# ==========================================
# PAGE 2: MERGE VISUALIZER
# ==========================================

@st.cache_data(
    show_spinner=False,
    max_entries=16
)
def generate_trace(name, vocab_size, text):

    tokenizer = load_tokenizer(
        name,
        vocab_size
    )

    visualizer = BPEVisualizer(tokenizer)

    return visualizer.trace(text)


def merge_visualizer_page():

    page_header(
        "BPE Merge Visualizer",
        "Inspect each learned BPE merge "
        "during encoding."
    )

    name, vocab_size, tokenizer = select_model(
        "visualizer",
        custom_only=True
    )

    text = text_input(
        "visualizer",
        MAX_TRACE_CHARS
    )

    if not text:

        st.info("Enter text to visualize merges.")

        return

    with st.spinner("Generating merge trace..."):

        trace = generate_trace(
            name,
            vocab_size,
            text
        )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Original bytes",
        trace["original_bytes"]
    )

    col2.metric(
        "Final tokens",
        trace["final_token_count"]
    )

    col3.metric(
        "Regex chunks",
        trace["chunk_count"]
    )

    col4.metric(
        "Merge iterations",
        trace["total_iterations"]
    )

    st.subheader("Preprocessing chunks")

    chunk_columns = []

    for chunk in trace["chunks"]:

        chunk_columns.append({
            "Chunk": chunk["chunk_index"] + 1,

            "Text": repr(chunk["text"]),

            "Initial bytes": len(
                chunk["initial_tokens"]
            ),

            "Final tokens": len(
                chunk["final_tokens"]
            ),

            "Merge iterations":
                chunk["total_iterations"]
        })

    st.dataframe(
        pd.DataFrame(chunk_columns),
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    chunk_index = st.selectbox(
        "Select chunk",
        range(len(trace["chunks"])),
        format_func=lambda index: (
            f"Chunk {index + 1}: "
            f"{trace['chunks'][index]['text']!r}"
        )
    )

    chunk = trace["chunks"][chunk_index]

    steps = chunk["steps"]

    total_steps = len(steps)

    st.subheader(
        f"Visualizing chunk {chunk_index + 1}"
    )

    if total_steps:

        step_number = st.slider(
            "Merge iteration",
            min_value=0,
            max_value=total_steps,
            value=0,
            key=(
                f"step_{name}_{vocab_size}_"
                f"{chunk_index}_{text}"
            )
        )

    else:

        step_number = 0

        st.info(
            "No learned merges apply to this chunk."
        )

    if step_number == 0:

        st.markdown("**Initial UTF-8 tokens**")

        render_tokens(
            tokenizer,
            chunk["initial_tokens"]
        )

    else:

        step = steps[step_number - 1]

        pair = step["selected_pair"]

        new_token = step["new_token"]

        st.markdown(
            f"### Merge {step_number} "
            f"of {total_steps}"
        )

        st.info(
            f"Selected pair: {pair} "
            f"→ Token {new_token['id']}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Pair frequency",
            step["selected_pair_frequency"]
        )

        col2.metric(
            "Tokens before",
            step["token_count_before"]
        )

        col3.metric(
            "Tokens after",
            step["token_count_after"]
        )

        st.markdown("**Before merge**")

        render_tokens(
            tokenizer,
            step["tokens_before"]
        )

        st.markdown("**After merge**")

        render_tokens(
            tokenizer,
            step["tokens_after"]
        )

        st.subheader("Adjacent pair frequencies")

        pair_rows = []

        for item in step["pair_frequencies"]:

            pair_rows.append({
                "Pair": str(item["pair"]),

                "Frequency": item["frequency"],

                "Learned merge":
                    item["learned_merge"],

                "Merge ID": item["merge_id"],

                "Selected":
                    item["pair"] == pair
            })

        st.dataframe(
            pd.DataFrame(pair_rows),
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    st.subheader("Final token sequence")

    render_tokens(
        tokenizer,
        trace["final_tokens"]
    )

    if (
        trace["round_trip_success"]
        and trace["matches_actual_encoding"]
    ):

        st.success(
            "The trace matches the actual "
            "tokenizer encoding."
        )

    else:

        st.error(
            "Trace verification failed."
        )

    st.download_button(
        "Download complete merge trace",
        data=json.dumps(
            trace,
            ensure_ascii=False,
            indent=4
        ),
        file_name="merge_trace.json",
        mime="application/json"
    )


# ==========================================
# PAGE 3: TOKENIZER COMPARISON
# ==========================================

def comparison_page():

    page_header(
        "Tokenizer Comparison",
        "Compare custom BPE implementations "
        "with pretrained GPT tokenizers."
    )

    selected = st.multiselect(
        "Select tokenizers",
        ALL_TOKENIZERS,
        default=ALL_TOKENIZERS
    )

    if not selected:

        st.warning(
            "Select at least one tokenizer."
        )

        return

    custom_names = [
        name for name in selected
        if name in CUSTOM_TOKENIZERS
    ]

    if custom_names:

        available_sets = [
            set(get_available_sizes(name))
            for name in custom_names
        ]

        common_sizes = sorted(
            set.intersection(*available_sets)
        )

        if not common_sizes:

            st.error(
                "Selected custom tokenizers have "
                "no common trained vocabulary size."
            )

            return

        vocab_size = st.selectbox(
            "Custom vocabulary size",
            common_sizes,
            index=len(common_sizes) - 1
        )

    else:

        vocab_size = 0

    text = text_input(
        "comparison",
        MAX_INPUT_CHARS
    )

    if not text:

        st.info("Enter text to compare tokenizers.")

        return

    rows = []

    token_results = []

    for name in selected:

        try:

            tokenizer = load_tokenizer(
                name,
                vocab_size
            )

            metrics = calculate_metrics(
                tokenizer,
                text
            )

            rows.append({
                "Tokenizer": name,

                "Vocabulary size":
                    get_vocab_size(tokenizer),

                "Token count":
                    metrics["token_count"],

                "Bytes per token": round(
                    metrics["compression_ratio"],
                    4
                ),

                "Tokens per word": round(
                    metrics["fertility"],
                    4
                ),

                "Encoding time (ms)": round(
                    metrics["encoding_time_ms"],
                    4
                ),

                "Round trip":
                    metrics["round_trip"]
            })

            token_results.append(
                (name, tokenizer, metrics)
            )

        except Exception as error:

            st.warning(
                f"{name}: {error}"
            )

    if not rows:

        return

    dataframe = pd.DataFrame(rows)

    st.subheader("Comparison results")

    st.dataframe(
        dataframe,
        use_container_width=True,
        hide_index=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Token count")

        st.bar_chart(
            dataframe.set_index(
                "Tokenizer"
            )["Token count"]
        )

    with col2:

        st.subheader("Compression ratio")

        st.bar_chart(
            dataframe.set_index(
                "Tokenizer"
            )["Bytes per token"]
        )

    best = dataframe.loc[
        dataframe["Token count"].idxmin()
    ]

    st.success(
        f"Fewest tokens for this input: "
        f"{best['Tokenizer']} "
        f"({best['Token count']} tokens)"
    )

    st.subheader("Token representations")

    for name, tokenizer, metrics in token_results:

        with st.expander(
            f"{name} — "
            f"{metrics['token_count']} tokens",
            expanded=True
        ):

            render_tokens(
                tokenizer,
                metrics["tokens"]
            )

    st.caption(
        "GPT tokenizers have substantially larger "
        "pretrained vocabularies. This is not an "
        "equal-vocabulary comparison with them."
    )

    st.download_button(
        "Download comparison CSV",
        data=dataframe.to_csv(index=False),
        file_name="tokenizer_comparison.csv",
        mime="text/csv"
    )


# ==========================================
# PAGE 4: VOCABULARY EXPLORER
# ==========================================

@st.cache_data(
    show_spinner=False,
    max_entries=12
)
def build_vocabulary(name, vocab_size):

    tokenizer = load_tokenizer(
        name,
        vocab_size
    )

    rows = []

    for token_id, raw in iter_vocabulary(
        tokenizer
    ):

        try:

            text = raw.decode("utf-8")

            valid_utf8 = True

        except UnicodeDecodeError:

            text = raw.decode(
                "utf-8",
                errors="replace"
            )

            valid_utf8 = False

        rows.append({
            "Token ID": token_id,

            "Text": text,

            "Representation": repr(text),

            "Bytes": str(list(raw)),

            "Hex": raw.hex(" "),

            "Byte count": len(raw),

            "Valid UTF-8": valid_utf8
        })

    return pd.DataFrame(rows)


def vocabulary_page():

    page_header(
        "Vocabulary Explorer",
        "Inspect learned tokens and their "
        "underlying byte representations."
    )

    name, vocab_size, tokenizer = select_model(
        "vocabulary"
    )

    with st.spinner("Loading vocabulary..."):

        dataframe = build_vocabulary(
            name,
            vocab_size
        )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Vocabulary ID space",
        get_vocab_size(tokenizer)
    )

    col2.metric(
        "Available entries",
        len(dataframe)
    )

    col3.metric(
        "Valid UTF-8 entries",
        int(dataframe["Valid UTF-8"].sum())
    )

    col1, col2 = st.columns(2)

    with col1:

        search_type = st.selectbox(
            "Search by",
            ["Text", "Token ID", "Hex"]
        )

    with col2:

        query = st.text_input(
            "Search vocabulary"
        )

    minimum_bytes = st.number_input(
        "Minimum token byte length",
        min_value=1,
        value=1,
        step=1
    )

    valid_only = st.checkbox(
        "Show only valid UTF-8 tokens"
    )

    filtered = dataframe[
        dataframe["Byte count"] >= minimum_bytes
    ]

    if valid_only:

        filtered = filtered[
            filtered["Valid UTF-8"]
        ]

    if query:

        if search_type == "Token ID":

            try:

                token_id = int(query)

                filtered = filtered[
                    filtered["Token ID"] == token_id
                ]

            except ValueError:

                st.warning(
                    "Token ID must be an integer."
                )

                return

        else:

            filtered = filtered[
                filtered[search_type]
                .str.contains(
                    query,
                    case=False,
                    regex=False,
                    na=False
                )
            ]

    sort_by = st.selectbox(
        "Sort by",
        ["Token ID", "Byte count"]
    )

    descending = st.checkbox(
        "Descending order"
    )

    filtered = filtered.sort_values(
        sort_by,
        ascending=not descending
    )

    st.write(
        f"Matching tokens: {len(filtered):,}"
    )

    if filtered.empty:

        st.info("No matching tokens found.")

        return

    page_size = 100

    total_pages = (
        len(filtered) + page_size - 1
    ) // page_size

    page = st.number_input(
        "Page",
        min_value=1,
        max_value=total_pages,
        value=1,
        step=1
    )

    start = (page - 1) * page_size

    end = start + page_size

    st.dataframe(
        filtered.iloc[start:end],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Page {page} of {total_pages}"
    )

    st.download_button(
        "Download filtered vocabulary",
        data=filtered.to_csv(index=False),
        file_name="vocabulary.csv",
        mime="text/csv"
    )


# ==========================================
# PAGE 5: PERFORMANCE DASHBOARD
# ==========================================

def performance_page():

    page_header(
        "Performance Dashboard",
        "Explore experimental results from "
        "the multilingual Wikipedia evaluation."
    )

    controlled_path = (
        RESULTS_DIR
        / "multilingual_controlled.csv"
    )

    test_path = (
        RESULTS_DIR
        / "multilingual_test.csv"
    )

    if not controlled_path.exists():

        st.warning(
            "Controlled evaluation results not found. "
            "Run evaluate_multilingual.py first."
        )

        return

    controlled = pd.read_csv(
        controlled_path
    )

    regex_rows = controlled[
        controlled["tokenizer"] == "regex"
    ]

    indic_rows = controlled[
        controlled["tokenizer"] == "indic"
    ]

    merged = regex_rows.merge(
        indic_rows,

        on=[
            "language",
            "vocab_size"
        ],

        suffixes=("_regex", "_indic")
    )

    if not merged.empty:

        merged["Token reduction (%)"] = (
            (
                merged["total_tokens_regex"]
                - merged["total_tokens_indic"]
            )
            / merged["total_tokens_regex"]
            * 100
        )

        largest_size = int(
            merged["vocab_size"].max()
        )

        st.subheader(
            f"Results at vocabulary size "
            f"{largest_size:,}"
        )

        columns = st.columns(3)

        for column, language in zip(
            columns,
            ["Kannada", "Hindi", "English"]
        ):

            row = merged[
                (merged["language"] == language)
                & (
                    merged["vocab_size"]
                    == largest_size
                )
            ]

            if not row.empty:

                value = float(
                    row.iloc[0][
                        "Token reduction (%)"
                    ]
                )

                column.metric(
                    language,
                    f"{value:.2f}%",
                    delta=(
                        f"{value:.2f}% reduction"
                    )
                )

        st.subheader(
            "IndicTokenizer token count reduction"
        )

        chart_data = merged.pivot(
            index="vocab_size",
            columns="language",
            values="Token reduction (%)"
        )

        st.line_chart(chart_data)

        st.caption(
            "Positive values indicate fewer tokens "
            "than RegexTokenizer. Negative values "
            "indicate more tokens."
        )

        st.dataframe(
            merged[[
                "language",
                "vocab_size",
                "total_tokens_regex",
                "total_tokens_indic",
                "Token reduction (%)"
            ]],
            use_container_width=True,
            hide_index=True
        )

    if test_path.exists():

        st.divider()

        st.subheader(
            "Multilingual test set comparison"
        )

        test_results = pd.read_csv(test_path)

        language = st.selectbox(
            "Select language",
            test_results[
                "language"
            ].unique().tolist()
        )

        metric = st.selectbox(
            "Evaluation metric",
            [
                "total_tokens",
                "compression_ratio",
                "fertility",
                "encoding_bytes_per_sec",
                "round_trip_accuracy"
            ]
        )

        filtered = test_results[
            test_results["language"] == language
        ]

        st.bar_chart(
            filtered.set_index(
                "tokenizer"
            )[metric]
        )

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    st.subheader("Experimental graphs")

    graphs = [
        "indic_improvement.png",
        "multilingual_comparison.png",
        "multilingual_compression.png",
        "multilingual_tokens.png",
        "multilingual_speed.png"
    ]

    for filename in graphs:

        path = RESULTS_DIR / filename

        if path.exists():

            with st.expander(
                filename,
                expanded=(
                    filename
                    == "indic_improvement.png"
                )
            ):

                st.image(
                    str(path),
                    use_container_width=True
                )

    st.download_button(
        "Download controlled evaluation results",
        data=controlled.to_csv(index=False),
        file_name="multilingual_controlled.csv",
        mime="text/csv"
    )


# ==========================================
# PAGE 6: ABOUT
# ==========================================

def about_page():

    page_header(
        "About IndicBPE",
        "An experimental multilingual "
        "byte-level BPE tokenizer."
    )

    st.markdown(
        """
        ## Project overview

        IndicBPE is an educational and experimental
        tokenizer project inspired by minbpe.

        It implements byte-level Byte Pair Encoding
        from scratch and extends conventional regex
        preprocessing to better support combining
        marks used in Indic languages.

        ## Implemented tokenizers

        - BasicTokenizer: unrestricted byte-level BPE.
        - RegexTokenizer: GPT-style preprocessing.
        - IndicTokenizer: combining-mark-aware
          preprocessing.
        - cl100k_base: pretrained GPT baseline.
        - o200k_base: pretrained GPT baseline.

        ## Original contribution

        IndicTokenizer extends Unicode-aware
        preprocessing to group letters, combining
        marks and zero-width joiners.

        This allows BPE to learn additional byte
        combinations within Indic-language words.

        ## Evaluation methodology

        The custom tokenizers are trained using
        identical multilingual Wikipedia text and
        matching vocabulary sizes.

        Training, validation and testing splits are
        maintained separately.

        ## Technologies

        - Python
        - Unicode and UTF-8
        - Byte Pair Encoding
        - Regex
        - Streamlit
        - Pandas
        - Matplotlib
        - Pytest
        - Hugging Face Datasets
        - Tiktoken

        ## Limitations

        The current tokenizer is an experimental
        implementation rather than a production-grade
        tokenizer.

        The combining-mark-aware pattern is not a
        complete linguistic word segmenter.

        Performance results depend on the training
        corpus, vocabulary size and evaluation data.

        ## References

        - [minbpe](https://github.com/karpathy/minbpe)
        - [tiktoken](https://github.com/openai/tiktoken)
        - [Wikipedia dataset](https://huggingface.co/datasets/wikimedia/wikipedia)
        """
    )


# ==========================================
# APPLICATION ENTRY POINT
# ==========================================

def main():

    apply_styles()

    with st.sidebar:

        st.title("🧩 IndicBPE")

        st.caption(
            "Multilingual Tokenizer Lab"
        )

        st.divider()

        page = st.radio(
            "Navigation",
            [
                "Tokenizer Playground",
                "Merge Visualizer",
                "Tokenizer Comparison",
                "Vocabulary Explorer",
                "Performance Dashboard",
                "About"
            ]
        )

        st.divider()

        st.markdown(
            """
            **Supported languages**

            English · Kannada · Hindi

            Additional Unicode text is also
            supported through byte-level encoding.
            """
        )

        st.caption("IndicBPE v1.0")

    pages = {
        "Tokenizer Playground":
            playground_page,

        "Merge Visualizer":
            merge_visualizer_page,

        "Tokenizer Comparison":
            comparison_page,

        "Vocabulary Explorer":
            vocabulary_page,

        "Performance Dashboard":
            performance_page,

        "About":
            about_page
    }

    pages[page]()


if __name__ == "__main__":

    main()