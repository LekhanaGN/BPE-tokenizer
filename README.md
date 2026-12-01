### Experimental Results

The proposed IndicTokenizer was evaluated against a conventional GPT-style RegexTokenizer using identical multilingual training data and vocabulary sizes of 512, 1,024 and 2,048.

At a vocabulary size of 2,048, IndicTokenizer achieved approximately **10.65% token count reduction for Kannada and 10.22% for Hindi**, with a corresponding 2.22% increase in English token count.

The results suggest that combining-mark-aware preprocessing can improve byte-level BPE tokenization efficiency for Indic languages while maintaining relatively comparable English tokenization efficiency within the evaluated dataset.