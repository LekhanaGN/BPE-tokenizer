from .regex import RegexTokenizer


INDIC_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{M}\p{N}\u200C\u200D]?"
    r"[\p{L}\p{M}\u200C\u200D]+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{M}\p{N}\u200C\u200D]+[\r\n]*"
    r"|\s*[\r\n]"
    r"|\s+(?!\S)"
    r"|\s+"
)


class IndicTokenizer(RegexTokenizer):

    def __init__(self, pattern=None):

        super().__init__(
            pattern=INDIC_PATTERN
            if pattern is None
            else pattern
        )