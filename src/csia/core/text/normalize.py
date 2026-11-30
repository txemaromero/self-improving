"""Text normalization and a dependency-free word tokenizer."""

from __future__ import annotations

import re
import string
import unicodedata

_PUNCT_TABLE = {ord(c): " " for c in string.punctuation}
_WS = re.compile(r"\s+")
_DIGITS = re.compile(r"\d+")
_WORD = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def normalize(
    text: str,
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
    remove_digits: bool = True,
    unicode_nfkc: bool = True,
) -> str:
    """Normalization used before shingling (Ap. B.1.1: no punctuation, lowercase, no numbers)."""
    if unicode_nfkc:
        text = unicodedata.normalize("NFKC", text)
    if lowercase:
        text = text.lower()
    if strip_punctuation:
        text = text.translate(_PUNCT_TABLE)
        # Unicode punctuation (curly quotes, dashes, ...)
        text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    if remove_digits:
        text = _DIGITS.sub(" ", text)
    return _WS.sub(" ", text).strip()


def word_tokenize(text: str) -> list[str]:
    """Words and individual punctuation marks; deterministic and language-agnostic enough for n-grams."""
    return _WORD.findall(text)
