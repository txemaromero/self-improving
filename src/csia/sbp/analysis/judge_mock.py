"""MockLLM responders for every SBP judge prompt (``smoke`` runs and tests).

Deterministic heuristics that answer in the format each prompt asks for. They stand in for a real judge so
that the analysis code can run end to end without an API; their numbers mean nothing about real data.

* relevance (``mideval_relevance_v1``, ``pair_irrelevance_v1``): RELEVANT iff the overlap coefficient of
  the two documents' content-word sets is at least :data:`RELEVANCE_OVERLAP`;
* novelty (``mideval_novelty_v1``): NEAR-DUPLICATE iff at least :data:`NOVELTY_COPY_FRACTION` of doc2's
  normalised word :data:`COPY_NGRAM`-grams occur in doc1;
* copying (``pair_copying_v1``): NEAR-DUPLICATE iff at least :data:`COPYING_FRACTION` of doc2's
  :data:`COPY_NGRAM`-grams occur in doc1 and the lengths differ by at most 25%;
* repetition (``repetition_v1``): REPETITIVE iff some normalised word :data:`REPETITION_SHINGLE`-shingle
  occurs twice (:func:`csia.core.text.has_shingle_repetition`);
* factuality (``factuality_thesis``, B.2.2): "not well defined" when first-person words make up at least
  :data:`PERSONAL_FRACTION` of the words or no capitalised word appears after a sentence start; otherwise
  "True" iff at least :data:`FACT_SUPPORT` of the content words are supported by (occur in) the knowledge
  set installed with :func:`mock_knowledge` (every well-defined document is "True" when none is set);
* concept analysis (``concept_analysis_thesis``, B.2.1): the summaries are the first
  :data:`SUMMARY_WORDS` words of each document and the concept joins the two most frequent content words
  of doc1 that also occur in doc2 with " + " (like the thesis' "coffee + San Diego");
* domain, type and relation classification: keyword votes (ties go to the first category listed),
  ``Other`` when no keyword matches.

Importing this module registers the responders in ``DEFAULT_REGISTRY``.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager

from csia.core.llm import DEFAULT_REGISTRY, LLMRequest, MockResponder, regex_responder
from csia.core.text import has_shingle_repetition, ngrams, normalize, word_tokenize
from csia.sbp.analysis.prompts import load_prompt

RELEVANCE_OVERLAP = 0.2
COPY_NGRAM = 8
NOVELTY_COPY_FRACTION = 0.5
COPYING_FRACTION = 0.8
REPETITION_SHINGLE = 8
PERSONAL_FRACTION = 0.03
FACT_SUPPORT = 0.5
SUMMARY_WORDS = 8

_WORD = re.compile(r"[A-Za-z][A-Za-z']+")
_SENT_START = re.compile(r"(?:^|[.!?]\s+|\n\s*)([A-Za-z']+)")
_FIRST_PERSON = frozenset(["i", "me", "my", "mine", "myself", "we", "us", "our", "ours"])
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
        "you",
        "your",
        "our",
        "out",
        "about",
        "more",
        "some",
        "can",
        "will",
        "would",
        "could",
        "should",
        "been",
        "being",
        "one",
        "all",
        "any",
        "just",
        "like",
        "only",
        "over",
        "such",
        "each",
        "other",
        "these",
        "those",
        "how",
        "why",
    ]
)

_knowledge: frozenset[str] = frozenset()

DOMAIN_KEYWORDS: dict[str, frozenset[str]] = {
    "Culture": frozenset(
        [
            "culture",
            "music",
            "film",
            "films",
            "book",
            "books",
            "art",
            "food",
            "coffee",
            "dance",
            "dancing",
            "family",
            "community",
            "story",
            "game",
            "games",
            "sport",
            "sports",
            "festival",
            "travel",
            "society",
            "dating",
        ]
    ),
    "Health": frozenset(
        [
            "health",
            "medical",
            "doctor",
            "disease",
            "symptom",
            "symptoms",
            "eye",
            "eyes",
            "pain",
            "treatment",
            "treatments",
            "patient",
            "vitamin",
            "dental",
            "hospital",
            "medicine",
            "infection",
            "diet",
        ]
    ),
    "Technology": frozenset(
        [
            "software",
            "computer",
            "app",
            "apps",
            "phone",
            "internet",
            "data",
            "email",
            "web",
            "html",
            "code",
            "device",
            "digital",
            "online",
            "technology",
            "program",
        ]
    ),
    "Politics": frozenset(
        [
            "election",
            "elections",
            "government",
            "policy",
            "party",
            "parties",
            "political",
            "president",
            "congress",
            "vote",
            "minister",
            "reform",
            "nuclear",
            "independence",
        ]
    ),
    "Psychology": frozenset(
        [
            "mind",
            "emotion",
            "emotions",
            "anxiety",
            "dream",
            "dreams",
            "personality",
            "feelings",
            "nostalgia",
            "stress",
            "psychology",
            "mental",
        ]
    ),
    "Science": frozenset(
        [
            "science",
            "scientific",
            "research",
            "physics",
            "chemistry",
            "biology",
            "carbon",
            "cell",
            "climate",
            "antarctic",
            "experiment",
        ]
    ),
}
TYPE_KEYWORDS: dict[str, frozenset[str]] = {
    "Method": frozenset(
        [
            "how",
            "guide",
            "tutorial",
            "method",
            "steps",
            "technique",
            "measurement",
            "preparation",
            "appraisal",
            "modding",
            "editing",
        ]
    ),
    "Event": frozenset(
        ["crisis", "war", "lawsuit", "event", "news", "destroys", "destruction", "attack", "cup", "announced"]
    ),
    "Comparison": frozenset(
        ["vs", "versus", "comparison", "compared", "than", "difference", "differences", "better"]
    ),
    "Analysis": frozenset(
        ["analysis", "effects", "benefits", "review", "evaluation", "impact", "causes", "breakdown"]
    ),
    "Phenomenon": frozenset(
        ["trend", "phenomenon", "lifestyle", "identity", "behavior", "behaviour", "weather"]
    ),
    "Theory": frozenset(["theory", "model", "framework", "hypothesis"]),
    "Symbol": frozenset(["symbol", "icon", "emblem", "flag", "logo"]),
}
RELATION_KEYWORDS: dict[str, frozenset[str]] = {
    "Scope": frozenset(["general", "overview", "introduction", "specific", "broader"]),
    "Perspectival": frozenset(
        ["personal", "objective", "subjective", "opinion", "experience", "experiences"]
    ),
    "Functional": frozenset(["troubleshooting", "forum", "review", "reviews", "question", "tutorial"]),
    "Causal": frozenset(["because", "cause", "causes", "leads", "leading", "result", "consequence", "due"]),
    "Contrastive": frozenset(["vs", "versus", "contrast", "compared", "comparison", "different"]),
}


@contextmanager
def mock_knowledge(texts: Iterable[str]) -> Iterator[None]:
    """Install the "established knowledge" the mock factuality judge checks documents against."""
    global _knowledge
    previous = _knowledge
    _knowledge = frozenset(w for t in texts for w in content_words(t))
    try:
        yield
    finally:
        _knowledge = previous


# --------------------------------------------------------------------------- text helpers
def content_words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text) if len(w) >= 3 and w.lower() not in _STOP]


def _norm_tokens(text: str) -> list[str]:
    return word_tokenize(normalize(text))


def _block(text: str, tag: str) -> str:
    """Content of the last ``<tag>\\n...\\n</tag>`` block (the data, after any examples)."""
    found = re.findall(rf"<{tag}>\n(.*?)\n</{tag}>", text, re.DOTALL)
    return found[-1] if found else ""


def overlap_coefficient(a: str, b: str) -> float:
    wa, wb = set(content_words(a)), set(content_words(b))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / min(len(wa), len(wb))


def copied_fraction(doc1: str, doc2: str, n: int = COPY_NGRAM) -> float:
    """Fraction of doc2's normalised word n-grams that occur in doc1 (1.0 for identical texts)."""
    t1, t2 = _norm_tokens(doc1), _norm_tokens(doc2)
    if len(t2) < n:
        return 1.0 if t2 and t2 == t1 else 0.0
    g1 = set(ngrams(t1, n))
    g2 = ngrams(t2, n)
    return sum(g in g1 for g in g2) / len(g2)


def mock_relevant(doc1: str, doc2: str) -> bool:
    return overlap_coefficient(doc1, doc2) >= RELEVANCE_OVERLAP


def mock_near_duplicate(doc1: str, doc2: str, *, strict: bool) -> bool:
    frac = copied_fraction(doc1, doc2)
    if not strict:
        return frac >= NOVELTY_COPY_FRACTION
    n1, n2 = len(_norm_tokens(doc1)), len(_norm_tokens(doc2))
    similar_length = min(n1, n2) >= 0.8 * max(n1, n2) if max(n1, n2) else True
    return frac >= COPYING_FRACTION and similar_length


def mock_repetitive(document: str) -> bool:
    return has_shingle_repetition(_norm_tokens(document), REPETITION_SHINGLE)


def mock_factuality(document: str) -> str:
    """ "undefined", "factual" or "non_factual" (see the module docstring)."""
    words = [w.lower() for w in _WORD.findall(document)]
    starts = {m.start(1) for m in _SENT_START.finditer(document)}
    named = [m for m in _WORD.finditer(document) if m.group(0)[0].isupper() and m.start() not in starts]
    if not words or sum(w in _FIRST_PERSON for w in words) / len(words) >= PERSONAL_FRACTION or not named:
        return "undefined"
    if not _knowledge:
        return "factual"
    cw = content_words(document)
    supported = sum(w in _knowledge for w in cw) / len(cw) if cw else 0.0
    return "factual" if supported >= FACT_SUPPORT else "non_factual"


def _vote(text: str, table: dict[str, frozenset[str]]) -> str:
    words = Counter(w.lower() for w in re.findall(r"[A-Za-z]+", text))
    scores = {label: sum(words[k] for k in keys) for label, keys in table.items()}
    best = max(scores.values())
    return "Other" if best == 0 else next(label for label, s in scores.items() if s == best)


def _summary(text: str) -> str:
    return " ".join(text.split()[:SUMMARY_WORDS]) or "empty document"


def mock_concept(doc1: str, doc2: str) -> str:
    c1 = Counter(content_words(doc1))
    shared = [w for w, _ in c1.most_common() if w in set(content_words(doc2))]
    picked = shared[:2] or [w for w, _ in c1.most_common(1)] or ["unknown"]
    return " + ".join(picked)


# --------------------------------------------------------------------------- responders
def _respond_relevance(req: LLMRequest, rng: random.Random) -> str:
    text = req.last_user_text
    d1, d2 = _block(text, "doc1"), _block(text, "doc2")
    ok = mock_relevant(d1, d2)
    reason = f"content-word overlap {overlap_coefficient(d1, d2):.2f}"
    return f"Reason: {reason}.\nVerdict: {'RELEVANT' if ok else 'IRRELEVANT'}"


def _respond_copy(strict: bool, positive: str, negative: str) -> Callable[[LLMRequest, random.Random], str]:
    def respond(req: LLMRequest, rng: random.Random) -> str:
        text = req.last_user_text
        d1, d2 = _block(text, "doc1"), _block(text, "doc2")
        dup = mock_near_duplicate(d1, d2, strict=strict)
        reason = f"{copied_fraction(d1, d2):.0%} of doc2's {COPY_NGRAM}-grams occur in doc1"
        return f"Reason: {reason}.\nVerdict: {positive if dup else negative}"

    return respond


def _respond_repetition(req: LLMRequest, rng: random.Random) -> str:
    rep = mock_repetitive(_block(req.last_user_text, "document"))
    reason = "a word shingle repeats" if rep else "no repeated shingle"
    return f"Reason: {reason}.\nVerdict: {'REPETITIVE' if rep else 'NOT REPETITIVE'}"


def _respond_factuality(req: LLMRequest, rng: random.Random) -> str:
    text = req.last_user_text
    marker = "Now, analyze the following document and provide your answer:\n"
    document = text.split(marker, 1)[1] if marker in text else text
    label = mock_factuality(document)
    if label == "undefined":
        return "<not well defined></not well defined>"
    return f"<well defined>{'True' if label == 'factual' else 'False'}</well defined>"


def _respond_concept(req: LLMRequest, rng: random.Random) -> str:
    text = req.last_user_text
    d1, d2 = _block(text, "doc1"), _block(text, "doc2")
    return (
        f"<doc1_summary> {_summary(d1)} </doc1_summary>\n"
        f"<concept_c> {mock_concept(d1, d2)} </concept_c>\n"
        f"<doc2_summary> {_summary(d2)} </doc2_summary>"
    )


def _classify_fields(text: str) -> str:
    return " ".join(_block(text, tag) for tag in ("concept", "doc1_summary", "doc2_summary"))


def _respond_domain(req: LLMRequest, rng: random.Random) -> str:
    label = _vote(_classify_fields(req.last_user_text), DOMAIN_KEYWORDS)
    return f"Reason: keyword match.\nVerdict: {label}"


def _respond_type(req: LLMRequest, rng: random.Random) -> str:
    label = _vote(_classify_fields(req.last_user_text), TYPE_KEYWORDS)
    return f"Reason: keyword match.\nVerdict: {label}"


def _respond_relation(req: LLMRequest, rng: random.Random) -> str:
    text = req.last_user_text
    s1, s2 = _block(text, "doc1_summary"), _block(text, "doc2_summary")
    label = _vote(f"{s1} {s2}", RELATION_KEYWORDS)
    return f"Relation: {s1} vs {s2}\nVerdict: {label}"


def _first_line(prompt_name: str) -> str:
    return load_prompt(prompt_name).split("\n", 1)[0]


def _responder(name: str, prompt_name: str, fn: Callable[[LLMRequest, random.Random], str]) -> MockResponder:
    return regex_responder(f"sbp/{name}", r"\A" + re.escape(_first_line(prompt_name)), fn, where="user")


RESPONDERS: tuple[MockResponder, ...] = (
    _responder("mideval-relevance", "mideval_relevance_v1.txt", _respond_relevance),
    _responder("pair-irrelevance", "pair_irrelevance_v1.txt", _respond_relevance),
    _responder("mideval-novelty", "mideval_novelty_v1.txt", _respond_copy(False, "NEAR-DUPLICATE", "NOVEL")),
    _responder(
        "pair-copying",
        "pair_copying_v1.txt",
        _respond_copy(True, "NEAR-DUPLICATE", "NOT NEAR-DUPLICATE"),
    ),
    _responder("repetition", "repetition_v1.txt", _respond_repetition),
    _responder("factuality", "factuality_thesis.txt", _respond_factuality),
    _responder("concept-analysis", "concept_analysis_thesis.txt", _respond_concept),
    _responder("concept-domain", "concept_domain_v1.txt", _respond_domain),
    _responder("concept-type", "concept_type_v1.txt", _respond_type),
    _responder("relation", "relation_v1.txt", _respond_relation),
)


def register() -> None:
    for r in RESPONDERS:
        DEFAULT_REGISTRY.register(r)


register()
