"""MockLLM responders for the summarization judge prompts (``smoke`` runs and tests).

Deterministic heuristics that answer in the JSON format the real judge is asked for:

* claims (``summary_claims_v1``): one claim per sentence of the ``<summary>`` block;
* truth (``summary_truth_v1``): a claim is true iff at least :data:`TRUE_OVERLAP` of its content words
  (lower-cased, 3+ characters, not stop words) occur in the ``<article>`` block;
* salience (``summary_salience_v1``): a claim is salient iff it has at least two capitalised words after the
  first word (named entities) or at least :data:`SALIENT_MIN_WORDS` words.

Importing this module registers the responders in ``DEFAULT_REGISTRY``.
"""

from __future__ import annotations

import json
import random
import re

from csia.core.llm import DEFAULT_REGISTRY, LLMRequest, MockResponder, regex_responder

TRUE_OVERLAP = 0.6
SALIENT_MIN_WORDS = 15

_SENT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[A-Za-z0-9']+")
_CAP = re.compile(r"^[A-Z][a-z]+")
_STOP = frozenset(
    [
        "the",
        "and",
        "was",
        "were",
        "his",
        "her",
        "its",
        "their",
        "they",
        "them",
        "that",
        "this",
        "with",
        "from",
        "into",
        "for",
        "are",
        "has",
        "had",
        "have",
        "not",
        "but",
        "who",
        "which",
        "what",
        "when",
        "where",
        "while",
        "there",
        "then",
        "than",
        "also",
        "very",
    ]
)


def _block(text: str, tag: str) -> str:
    m = re.search(rf"<{tag}>\n(.*?)\n</{tag}>", text, re.DOTALL)
    return m.group(1) if m else ""


def _claims_block(text: str) -> list[str]:
    out = []
    for line in _block(text, "claims").splitlines():
        m = re.match(r"\s*\d+\.\s+(.*)", line)
        if m:
            out.append(m.group(1).strip())
    return out


def mock_split_claims(summary: str) -> list[str]:
    return [s.strip() for s in _SENT.split(summary.replace("\n", " ")) if len(s.strip()) > 3]


def _content_words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text) if len(w) >= 3 and w.lower() not in _STOP]


def mock_is_true(claim: str, article: str) -> bool:
    words = _content_words(claim)
    if not words:
        return False
    vocab = set(_content_words(article))
    return sum(w in vocab for w in words) / len(words) >= TRUE_OVERLAP


def mock_is_salient(claim: str) -> bool:
    words = _WORD.findall(claim)
    caps = sum(bool(_CAP.match(w)) for w in words[1:])
    return caps >= 2 or len(words) >= SALIENT_MIN_WORDS


def _respond_claims(req: LLMRequest, rng: random.Random) -> str:
    return json.dumps(mock_split_claims(_block(req.last_user_text, "summary")))


def _respond_truth(req: LLMRequest, rng: random.Random) -> str:
    text = req.last_user_text
    article = _block(text, "article")
    rows = []
    for i, claim in enumerate(_claims_block(text), start=1):
        ok = mock_is_true(claim, article)
        rows.append(
            {"id": i, "reason": "word overlap with the article", "verdict": "true" if ok else "false"}
        )
    return json.dumps(rows)


def _respond_salience(req: LLMRequest, rng: random.Random) -> str:
    rows = []
    for i, claim in enumerate(_claims_block(req.last_user_text), start=1):
        label = "salient" if mock_is_salient(claim) else "cosmetic"
        rows.append({"id": i, "reason": "entity/length heuristic", "label": label})
    return json.dumps(rows)


RESPONDERS: tuple[MockResponder, ...] = (
    regex_responder(
        "entigraph/summary-claims",
        r"^You will break a summary into atomic claims\.",
        _respond_claims,
        where="user",
    ),
    regex_responder(
        "entigraph/summary-truth",
        r"^You will check claims against a source text\.",
        _respond_truth,
        where="user",
    ),
    regex_responder(
        "entigraph/summary-salience",
        r"^You will decide which claims about a source text are salient\.",
        _respond_salience,
        where="user",
    ),
)


def register() -> None:
    for r in RESPONDERS:
        DEFAULT_REGISTRY.register(r)


register()
