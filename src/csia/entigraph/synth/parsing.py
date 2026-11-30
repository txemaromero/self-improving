"""Robust parsing of the entity-extraction JSON (§2.2.2 step 1).

LMs wrap JSON in prose or code fences, use curly quotes, leave trailing commas or truncate. We scan for
balanced ``{...}`` objects, try to load each, then apply conservative repairs; the caller re-samples
(with a new ``sample_index``) when parsing still fails.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")
_QUOTES = {"“": '"', "”": '"', "‘": "'", "’": "'"}


def _normalise_quotes(text: str) -> str:
    for a, b in _QUOTES.items():
        text = text.replace(a, b)
    return text


def _balanced_end(text: str, start: int) -> int | None:
    """Index of the ``}`` closing the object opened at ``start`` (string-aware), or None."""
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


def _balanced_objects(text: str) -> Iterator[str]:
    """Every top-level balanced ``{...}`` substring, left to right."""
    start = text.find("{")
    while start != -1:
        end = _balanced_end(text, start)
        if end is None:  # unbalanced (e.g. truncated output): try the next opening brace
            start = text.find("{", start + 1)
            continue
        yield text[start : end + 1]
        start = text.find("{", end + 1)


def _load(candidate: str) -> dict[str, Any] | None:
    fixed = _TRAILING_COMMA.sub(r"\1", candidate)
    attempts = [candidate, fixed]
    if '"' not in fixed and "'" in fixed:  # Python-style dict with single quotes only
        attempts.append(fixed.replace("'", '"'))
    for attempt in attempts:
        try:
            obj = json.loads(attempt)
        except json.JSONDecodeError:
            continue
        return obj if isinstance(obj, dict) else None
    return None


def iter_json_objects(text: str) -> Iterator[dict[str, Any]]:
    """All JSON objects recoverable from ``text`` (code-fenced ones first), in order."""
    sources = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for src in sources:
        for cand in _balanced_objects(_normalise_quotes(src)):
            obj = _load(cand)
            if obj is not None:
                yield obj


def extract_json_object(text: str) -> dict[str, Any] | None:
    return next(iter_json_objects(text), None)


def parse_entities(text: str) -> tuple[str, list[str]] | None:
    """Return (summary, entities) from the first object that has an ``entities`` key, or None.

    Entities are whitespace-normalised, non-empty and de-duplicated case-insensitively (first kept)."""
    obj = next((o for o in iter_json_objects(text) if "entities" in o), None)
    if obj is None:
        return None
    ents = obj.get("entities")
    if not isinstance(ents, list):
        return None
    seen: set[str] = set()
    entities: list[str] = []
    for e in ents:
        if not isinstance(e, str):
            continue
        e = " ".join(e.split())
        if e and e.lower() not in seen:
            seen.add(e.lower())
            entities.append(e)
    if not entities:
        return None
    summary = obj.get("summary", "")
    return (summary if isinstance(summary, str) else str(summary)), entities
