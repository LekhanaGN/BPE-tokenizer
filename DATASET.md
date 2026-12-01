# Dataset Information and Attribution

## Dataset Source

- Dataset: Wikimedia Wikipedia
- Provider: Wikimedia contributors
- Distribution platform: Hugging Face
- Snapshot: November 1, 2023
- Source: https://huggingface.co/datasets/wikimedia/wikipedia

## Dataset Configurations

| Language | Configuration |
|---|---|
| English | 20231101.en |
| Kannada | 20231101.kn |
| Hindi | 20231101.hi |

## Dataset Preparation

The preparation pipeline performs the following operations:

1. Streams Wikipedia articles.
2. Removes empty and excessively short articles.
3. Removes exact duplicate excerpts within each language.
4. Truncates articles to a maximum of 2000 characters.
5. Preserves Unicode letters, combining marks and punctuation.
6. Splits articles into training, validation and testing sets.
7. Retains article IDs, titles and source URLs.

## Dataset Usage

The dataset is used for training and evaluating experimental multilingual BPE tokenizers.

Downloaded article text is excluded from the GitHub repository. The preparation script is provided to reproduce the dataset locally.

## Attribution and Licensing

Wikipedia content is created by its contributors and is subject to applicable Wikimedia licensing terms, including Creative Commons Attribution-ShareAlike requirements where applicable.

Individual articles may contain additional licensing or attribution requirements.

Refer to:

- https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use
- https://creativecommons.org/licenses/by-sa/4.0/
- https://huggingface.co/datasets/wikimedia/wikipedia

The project source-code license does not replace or override the licensing requirements of Wikipedia content or third-party dependencies.

## Limitations

Wikipedia primarily represents encyclopedic writing. The collected excerpts may not represent conversational language, regional dialects or all Indic-language writing styles.

Exact duplicate removal does not guarantee the absence of near-duplicate content.