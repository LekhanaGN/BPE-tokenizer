## Live Demo

[Launch IndicBPE Playground](https://bpe-tokenizerz.streamlit.app/)
An Indic-aware byte-level BPE tokenizer built from scratch, featuring multilingual evaluation, approximately 10% token reduction for Kannada and Hindi, interactive merge visualization and a Streamlit playground.
# IndicBPE

**An Indic-aware byte-level BPE tokenizer built from scratch.**

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-red)
![BPE](https://img.shields.io/badge/Algorithm-Byte%20Pair%20Encoding-purple)
![Unicode](https://img.shields.io/badge/Unicode-Multilingual-green)

IndicBPE is an educational and experimental multilingual tokenizer that implements Byte Pair Encoding (BPE) from scratch and introduces combining-mark-aware preprocessing to improve tokenization efficiency for Indic languages.

The project is inspired by Andrej Karpathy's minbpe implementation and extends it through multilingual experimentation, controlled evaluation, merge visualization and an interactive web playground.

## Key Features

- Byte-level BPE implementation from scratch.
- Basic, regex-based and Indic-aware tokenizers.
- Unicode and UTF-8 support.
- Special token registration and controlled encoding.
- Model serialization and vocabulary export.
- Real-world multilingual Wikipedia dataset pipeline.
- Controlled multilingual evaluation.
- Comparison with pretrained GPT tokenizers.
- Step-by-step BPE merge visualization.
- Interactive Streamlit playground.
- Searchable vocabulary explorer.
- Automated testing and continuous integration.

## Motivation

Conventional GPT-style regex preprocessing may separate Unicode combining marks from letters in Indic-language text. These preprocessing boundaries can restrict the byte combinations that BPE is able to learn.

IndicBPE investigates whether combining-mark-aware preprocessing can reduce token fragmentation and improve tokenization efficiency for Kannada and Hindi.

## Implemented Tokenizers

| Tokenizer | Description |
|---|---|
| BasicTokenizer | Standard unrestricted byte-level BPE |
| RegexTokenizer | GPT-style regex preprocessing followed by BPE |
| IndicTokenizer | Combining-mark-aware preprocessing followed by BPE |
| cl100k_base | Pretrained GPT tokenizer baseline |
| o200k_base | Pretrained GPT tokenizer baseline |

## Indic-Aware Preprocessing

IndicTokenizer extends the preprocessing character classes to account for Unicode letters, combining marks and zero-width joiners.

```regex
\p{L}\p{M}\u200C\u200D
```

This allows BPE to learn byte combinations within Indic-language sequences that may otherwise be separated by preprocessing boundaries.

The underlying BPE merge algorithm remains unchanged.

## Architecture

```mermaid
flowchart TD
    A[Input Text] --> B[Tokenizer Selection]
    B --> C[BasicTokenizer]
    B --> D[RegexTokenizer]
    B --> E[IndicTokenizer]
    C --> F[UTF-8 Byte Encoding]
    D --> F
    E --> F
    F --> G[Learned BPE Merges]
    G --> H[Token IDs]
    H --> I[Decoding]
    H --> J[Merge Visualizer]
    H --> K[Performance Metrics]
    J --> L[Streamlit Playground]
    K --> L
```

## Experimental Results

The custom tokenizers were evaluated using identical multilingual training data and matching vocabulary sizes.

### Token Count Reduction

The following approximate results represent IndicTokenizer relative to RegexTokenizer.

| Vocabulary Size | English | Kannada | Hindi |
|---:|---:|---:|---:|
| 512 | -1.55% | 2.25% | 3.80% |
| 1024 | -1.37% | 6.74% | 7.82% |
| 2048 | -2.22% | 10.65% | 10.22% |

Positive values indicate fewer tokens. Negative values indicate an increase in token count.

![IndicTokenizer Improvement](results/indic_improvement.png)

At a vocabulary size of 2048, IndicTokenizer achieved approximately:

- 10.65% fewer tokens for Kannada.
- 10.22% fewer tokens for Hindi.
- 2.22% more tokens for English.

These results suggest that combining-mark-aware preprocessing can improve Indic-language tokenization efficiency within the evaluated dataset, with a relatively small English tokenization trade-off.

## Evaluation Methodology

The evaluation uses English, Kannada and Hindi Wikipedia articles.

- Dataset: Wikimedia Wikipedia, November 2023 snapshot.
- Articles collected: 1000 per language.
- Training split: 80%.
- Validation split: 10%.
- Testing split: 10%.
- Random seed: 42.
- Training byte budget: approximately 30,000 bytes per language.
- Vocabulary sizes: 512, 1024 and 2048.

All custom tokenizers use identical training text for controlled comparison.

Validation data is used for vocabulary selection, while test data is used for final evaluation.

## Evaluation Metrics

| Metric | Description |
|---|---|
| Token count | Number of generated tokens |
| Bytes per token | UTF-8 bytes represented per token |
| Fertility | Average tokens per whitespace-delimited word |
| Encoding throughput | Input bytes processed per second |
| Decoding throughput | Tokens decoded per second |
| Round-trip accuracy | Percentage of inputs reconstructed correctly |
| Token count reduction | Relative reduction compared with RegexTokenizer |

Bytes per token measures tokenization efficiency rather than actual compressed file size.

## Installation

Python 3.11 or newer is recommended.

Clone the repository using its GitHub URL and navigate into the project directory.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Basic Usage

```python
from tokenizer import BasicTokenizer

tokenizer = BasicTokenizer()

tokenizer.train(
    "hello world hello world",
    vocab_size=270
)

tokens = tokenizer.encode("hello world")

print(tokens)
print(tokenizer.decode(tokens))
```

## IndicTokenizer Usage

```python
from tokenizer import IndicTokenizer

tokenizer = IndicTokenizer()

tokenizer.train(
    "ಕನ್ನಡ ಕನ್ನಡ नमस्ते नमस्ते",
    vocab_size=280
)

text = "ಕನ್ನಡ नमस्ते"

tokens = tokenizer.encode(text)

print(tokens)
print(tokenizer.decode(tokens))
```

## Loading a Pretrained Custom Model

```python
from tokenizer import IndicTokenizer

tokenizer = IndicTokenizer()

tokenizer.load(
    "models/multilingual/indic_2048.model.json"
)

tokens = tokenizer.encode("ಕನ್ನಡ")

print(tokens)
print(tokenizer.decode(tokens))
```

## Interactive Web Playground

Launch the application:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

The application provides:

1. Tokenizer Playground.
2. BPE Merge Visualizer.
3. Tokenizer Comparison.
4. Vocabulary Explorer.
5. Performance Dashboard.
6. Project Information.

## Reproducing the Experiments

Prepare the Wikipedia dataset:

```bash
python prepare_dataset.py
```

Train the multilingual models:

```bash
python train_multilingual.py
```

Evaluate the models:

```bash
python evaluate_multilingual.py
```

Generate experimental graphs:

```bash
python visualize_multilingual.py
```

Visualize individual merge operations:

```bash
python visualize_merges.py --tokenizer all --text "Hello ಕನ್ನಡ नमस्ते"
```

## Testing

Run the complete test suite:

```bash
python -m pytest -v
```

Generate a coverage report:

```bash
python -m pytest --cov=tokenizer --cov=app_utils --cov-report=html
```

GitHub Actions is configured to run automated tests across multiple Python versions.

## Technologies Used

- Python
- Byte Pair Encoding
- Unicode and UTF-8
- Regex
- Streamlit
- Pandas
- Matplotlib
- Pytest
- Hugging Face Datasets
- Tiktoken
- GitHub Actions

## Limitations

- The current Python BPE implementation is intended for education and experimentation rather than large-scale production training.
- The evaluation uses a limited multilingual training corpus.
- Only English, Kannada and Hindi have been systematically evaluated.
- The Indic-aware pattern is not a complete linguistic word segmenter.
- GPT baselines use substantially larger pretrained vocabularies.
- The experiments do not establish statistical significance across multiple training seeds.
- Improved tokenization efficiency does not automatically imply improved downstream language-model performance.

## Future Work

- Efficient BPE training using incremental pair-frequency updates.
- Additional Indic-language support.
- Larger multilingual training corpora.
- Multiple-seed evaluation.
- Vocabulary allocation analysis.
- Comparison with additional multilingual tokenizers.
- Downstream language-model evaluation.
- Production-oriented tokenizer packaging.

## Dataset Attribution

The experiments use the Wikimedia Wikipedia dataset distributed through Hugging Face.

Article titles, IDs and source URLs are retained by the dataset preparation pipeline.

See DATASET.md for additional attribution and dataset information.

## Acknowledgements

- [Andrej Karpathy — minbpe](https://github.com/karpathy/minbpe)
- [OpenAI — tiktoken](https://github.com/openai/tiktoken)
- [Wikimedia Wikipedia Dataset](https://huggingface.co/datasets/wikimedia/wikipedia)
- [Unicode Standard](https://www.unicode.org/)
- [Streamlit](https://streamlit.io/)

## License

See LICENSE for the project source-code license. Third-party datasets and libraries remain subject to their respective licenses.