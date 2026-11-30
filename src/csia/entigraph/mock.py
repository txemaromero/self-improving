"""MockLLM responders for every EntiGraph prompt (``smoke`` runs and tests).

Responses are built from the article in the user message, so the synthetic corpus is grounded in the
source like the real one, and they are deterministic given (request, seed). Entity extraction
occasionally wraps its JSON in prose/code fences or truncates it, to exercise robust parsing and
re-sampling. Importing this module registers the responders in ``DEFAULT_REGISTRY``.
"""

from __future__ import annotations

import json
import random
import re

from csia.core.llm import DEFAULT_REGISTRY, LLMRequest, MockResponder, regex_responder

_DOC = re.compile(r"### Document Content:\n(.*?)(?:\n### Entities:\n|\Z)", re.DOTALL)
_ENTS = re.compile(r"### Entities:\n((?:- .*\n?)+)")
_TITLE = re.compile(r'^"(.+?)",')
_CAPS = re.compile(r"\b[A-Z][a-z]+(?: (?:of )?[A-Z][a-z]+)*\b")
_STOP = {
    "The",
    "Every",
    "People",
    "One",
    "Here",
    "There",
    "This",
    "It",
    "In",
    "A",
    "An",
    "He",
    "She",
    "They",
    "We",
    "Question",
    "Answer",
    "So",
    "Hello",
}
_SENT = re.compile(r"(?<=[.!?])\s+")


def _document(req: LLMRequest) -> str:
    m = _DOC.search(req.last_user_text)
    return m.group(1).strip() if m else req.last_user_text


def _title(doc: str) -> str:
    m = _TITLE.match(doc.strip())
    return m.group(1) if m else "the article"


def _sentences(doc: str) -> list[str]:
    body = doc.split("\n", 1)[1] if doc.startswith('"') and "\n" in doc else doc
    return [s.strip() for s in _SENT.split(body.replace("\n", " ")) if len(s.strip()) > 3]


def _entities_of(doc: str, limit: int = 8) -> list[str]:
    out: list[str] = []
    for m in _CAPS.finditer(doc):
        e = m.group(0)
        if e not in _STOP and e not in out:
            out.append(e)
        if len(out) >= limit:
            break
    return out


def _respond_entities(req: LLMRequest, rng: random.Random) -> str:
    doc = _document(req)
    sents = _sentences(doc)
    payload = json.dumps({"summary": " ".join(sents[:2]), "entities": _entities_of(doc)}, indent=2)
    roll = rng.random()
    if roll < 0.15:
        return payload[: len(payload) // 2]  # truncated: unparseable, forces a re-sample
    if roll < 0.40:
        return f"Here is the analysis of the article.\n```json\n{payload}\n```\nLet me know if you need more."
    return payload


def _respond_relations(req: LLMRequest, rng: random.Random) -> str:
    doc = _document(req)
    title = _title(doc)
    m = _ENTS.search(req.last_user_text)
    ents = [line[2:].strip() for line in m.group(1).splitlines() if line.startswith("- ")] if m else []
    sents = _sentences(doc)
    parts = []
    for e in ents:
        about = [s for s in sents if e in s] or sents[:1]
        rng.shuffle(about)
        parts.append(f"### Discussion of {title} in relation to {e}\n" + " ".join(about[:3]))
    both = [s for s in sents if sum(e in s for e in ents) >= 2]
    joined = ", ".join(ents[:-1]) + f" and {ents[-1]}" if len(ents) > 1 else "".join(ents)
    inter = " ".join(both[:2]) or f"In {title}, {joined} appear in the same story."
    parts.append(f"### Discussion of Interaction between {joined} in context of {title}\n{inter}")
    return "\n\n".join(parts)


_SIMPLE = {"worked": "had a job", "carried": "held", "evening": "night", "decided": "chose", "quiet": "calm"}
_FANCY = {
    "worked": "laboured",
    "carried": "bore",
    "evening": "eventide",
    "quiet": "hushed",
    "town": "township",
}


def _rephrase(req: LLMRequest, rng: random.Random, table: dict[str, str]) -> str:
    doc = _document(req)
    sents = _sentences(doc)
    rng.shuffle(sents)
    text = " ".join(sents)
    for a, b in table.items():
        text = text.replace(a, b)
    return f"{_title(doc)}. {text}"


def _respond_qa(req: LLMRequest, rng: random.Random) -> str:
    doc = _document(req)
    qa = []
    for s in _sentences(doc):
        ents = _entities_of(s, 1)
        subject = ents[0] if ents else "this article"
        qa.append(f"Question: What does the article say about {subject}?\nAnswer: {s}")
    rng.shuffle(qa)
    return "\n\n".join(qa)


RESPONDERS: tuple[MockResponder, ...] = (
    regex_responder(
        "entigraph/entities", r"^As a knowledge analyzer, your task", _respond_entities, where="system"
    ),
    regex_responder(
        "entigraph/relations", r"^You will act as a knowledge analyzer", _respond_relations, where="system"
    ),
    regex_responder(
        "entigraph/rephrase-easy",
        r"rephrase it in simpler terms",
        lambda r, g: _rephrase(r, g, _SIMPLE),
        where="system",
    ),
    regex_responder(
        "entigraph/rephrase-medium",
        r"rephrase it in different terms",
        lambda r, g: _rephrase(r, g, {}),
        where="system",
    ),
    regex_responder(
        "entigraph/rephrase-hard",
        r"rephrase it in more sophisticated terms",
        lambda r, g: _rephrase(r, g, _FANCY),
        where="system",
    ),
    regex_responder("entigraph/qa-sft", r"question answering format", _respond_qa, where="system"),
)


def register() -> None:
    for r in RESPONDERS:
        DEFAULT_REGISTRY.register(r)


register()
