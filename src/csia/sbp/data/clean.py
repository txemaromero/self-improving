"""Document cleaning for D_pretrain (§3.4.1).

The thesis starts from DCLM-baseline deduplicated by Zyphra (``Zyphra/dclm-dedup``, ~769B tokens) and
cleans it by "normalising repeated newlines, removing long URLs and fixing malformed Unicode"; documents
longer than 4,096 tokens are then dropped (→ 582M documents, 482B tokens). Using ``ftfy`` for the Unicode
repair and the URL length threshold are our choices (DECISIONS D-SBP-10).
"""

from __future__ import annotations

import re

import ftfy
from pydantic import Field

from csia.core.config.schema import StrictModel

MAX_DOC_TOKENS = 4096  # §3.4.1: documents longer than 4,096 tokens are filtered out

_NEWLINES = re.compile(r"\n{3,}")
_SPACES = re.compile(r"[ \t]+\n")
_URL = re.compile(r"https?://\S+|www\.\S+")


class CleanConfig(StrictModel):
    max_url_chars: int = Field(default=100, gt=0)  # URLs longer than this are removed (D-SBP-10)
    fix_unicode: bool = True
    max_doc_tokens: int = Field(default=MAX_DOC_TOKENS, gt=0)
    min_doc_chars: int = Field(default=1, ge=0)


def clean_text(text: str, cfg: CleanConfig) -> str:
    if cfg.fix_unicode:
        text = ftfy.fix_text(text)
    text = _URL.sub(lambda m: "" if len(m.group(0)) > cfg.max_url_chars else m.group(0), text)
    text = _SPACES.sub("\n", text)
    text = _NEWLINES.sub("\n\n", text)  # repeated newlines → one blank line
    return text.strip()
